//! Real absolute-value rewrites for sparse symbolic differentiation.
//!
//! The core differentiator has no `Abs` rule. Sparse AD is a real binary64
//! engine, so `Abs(u)` is first rewritten to the exact real identity
//! `sqrt(u^2)` and differentiated through the kernel's rational-power rules.
//! Recovered entries are then normalized back to `Abs` powers, which also
//! removes square-radical guards whose singular factor has cancelled: for
//! example `6*x^2*(x^2)^(-1/2)` becomes the everywhere-defined `6*Abs(x)`.
//! Nonreal arguments are rejected, and source guards plus non-smooth source
//! occurrences keep their guards during normalization.

use std::collections::HashSet;

use num_traits::{Signed, ToPrimitive};
use symrs::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use symrs_core::{DomainCondition, Expr, ExprView};

use super::SparseAdError;

pub(super) fn realify(expr: &Expr) -> Result<Expr, SparseAdError> {
    if !contains_absolute(expr) {
        return Ok(expr.clone());
    }
    rewrite(expr)
}

pub(super) fn normalize(expr: &Expr, provenance: &Provenance) -> Result<Expr, SparseAdError> {
    if !needs_normalization(expr) {
        return Ok(expr.clone());
    }
    let value = normalize_value(&expr.without_conditions())?;
    let mut kept = provenance.source_conditions.clone();
    kept.extend(
        expr.domain_conditions()
            .iter()
            .filter(|condition| keep_condition(condition, &value, provenance))
            .cloned(),
    );
    let normalized = value.without_conditions().with_conditions(kept);
    if normalized == *expr {
        Ok(expr.clone())
    } else {
        Ok(normalized)
    }
}

fn rewrite(expr: &Expr) -> Result<Expr, SparseAdError> {
    let conditions = expr.domain_conditions().to_vec();
    let value = match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => return Ok(expr.clone()),
        ExprView::Add(terms) => {
            Expr::add(terms.iter().map(rewrite).collect::<Result<Vec<_>, _>>()?)
        }
        ExprView::Mul(factors) => {
            Expr::mul(factors.iter().map(rewrite).collect::<Result<Vec<_>, _>>()?)
        }
        ExprView::Pow { base, exponent } => Expr::pow(rewrite(base)?, exponent.clone())?,
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(rewrite(base)?, exponent.clone())?
        }
        ExprView::Function { function, args }
            if matches!(function.name(), "Abs" | "abs") && args.len() == 1 =>
        {
            let argument = rewrite(&args[0])?;
            if contains_imaginary_unit(&argument) {
                return Err(SparseAdError::NonrealAbsolute(argument));
            }
            let square = Expr::pow(argument, 2)?;
            Expr::apply("sqrt", [square])
        }
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter().map(rewrite).collect::<Result<Vec<_>, _>>()?,
        ),
    };
    Ok(value.with_conditions(conditions))
}

fn normalize_value(expr: &Expr) -> Result<Expr, SparseAdError> {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => Ok(expr.clone()),
        ExprView::Add(terms) => {
            let normalized = terms
                .iter()
                .map(normalize_value)
                .collect::<Result<Vec<_>, _>>()?;
            if normalized.as_slice() == terms {
                Ok(expr.clone())
            } else {
                Ok(Expr::add(normalized))
            }
        }
        ExprView::Mul(factors) => {
            let normalized = factors
                .iter()
                .map(normalize_value)
                .collect::<Result<Vec<_>, _>>()?;
            if normalized.as_slice() == factors {
                Ok(expr.clone())
            } else {
                normalize_product(normalized)
            }
        }
        ExprView::Pow { base, exponent } => {
            let normalized = normalize_value(base)?;
            if normalized == *base {
                Ok(expr.clone())
            } else {
                Ok(Expr::pow(normalized, exponent.clone())?)
            }
        }
        ExprView::RationalPow { base, exponent } => {
            if let Some(operand) = square_operand(base)
                && exponent.denom().to_i32() == Some(2)
            {
                let operand = normalize_value(operand)?;
                return Ok(Expr::pow(absolute(operand), exponent.numer().clone())?);
            }
            let normalized = normalize_value(base)?;
            if normalized == *base {
                Ok(expr.clone())
            } else {
                Ok(Expr::pow_rational(normalized, exponent.clone())?)
            }
        }
        ExprView::Function { function, args } => {
            let normalized = args
                .iter()
                .map(normalize_value)
                .collect::<Result<Vec<_>, _>>()?;
            if normalized.as_slice() == args {
                Ok(expr.clone())
            } else {
                Ok(Expr::apply(function.name(), normalized))
            }
        }
    }
}

fn normalize_product(factors: Vec<Expr>) -> Result<Expr, SparseAdError> {
    let absolute_operands: Vec<Expr> = factors.iter().filter_map(absolute_base).cloned().collect();
    if absolute_operands.is_empty() {
        return Ok(Expr::mul(factors));
    }
    let rewritten = factors
        .into_iter()
        .map(|factor| match factor.view() {
            ExprView::Pow {
                base: value,
                exponent,
            } if exponent.to_i32().is_some_and(|e| e >= 2 && e % 2 == 0)
                && absolute_operands.iter().any(|operand| operand == value) =>
            {
                Expr::pow(absolute(value.clone()), exponent.clone())
            }
            _ => Ok(factor),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::mul(rewritten))
}

fn keep_source_condition(condition: &DomainCondition) -> bool {
    match condition {
        DomainCondition::Predicate { name, args } => {
            let predicate = name.as_ref();
            if predicate == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                && args.len() == 1
                && square_operand(&args[0]).is_some()
            {
                return false;
            }
            if predicate == REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                && args.len() == 2
                && square_operand(&args[0]).is_some()
            {
                return !args[1]
                    .as_rational()
                    .is_some_and(|exponent| exponent.is_positive());
            }
            true
        }
        _ => true,
    }
}

pub(super) struct Provenance {
    smooth: Vec<Expr>,
    blocked: Vec<Expr>,
    source_conditions: Vec<DomainCondition>,
}

impl Provenance {
    pub(super) fn new(sources: &[Expr], order: u8) -> Self {
        let mut smooth = Vec::new();
        let mut blocked = Vec::new();
        for source in sources {
            let mut pending = vec![source];
            let mut visited = HashSet::new();
            while let Some(node) = pending.pop() {
                if !visited.insert(node as *const Expr) {
                    continue;
                }
                match node.view() {
                    ExprView::Function { function, args }
                        if matches!(function.name(), "Abs" | "abs") && args.len() == 1 =>
                    {
                        blocked.push(args[0].clone());
                        pending.extend(args[0].children());
                    }
                    ExprView::Pow { base, exponent } => {
                        if let Some(operand) = absolute_argument(base) {
                            classify_absolute_power(
                                operand,
                                exponent.to_i64(),
                                order,
                                &mut smooth,
                                &mut blocked,
                            );
                            pending.extend(operand.children());
                        } else {
                            pending.push(base);
                        }
                    }
                    ExprView::RationalPow { base, exponent }
                        if exponent.denom().to_i32() == Some(2) =>
                    {
                        if let Some(operand) = square_operand(base) {
                            classify_absolute_power(
                                operand,
                                exponent.numer().to_i64(),
                                order,
                                &mut smooth,
                                &mut blocked,
                            );
                            pending.extend(operand.children());
                        } else {
                            pending.push(base);
                        }
                    }
                    _ => pending.extend(node.children()),
                }
            }
        }
        let source_conditions = sources
            .iter()
            .flat_map(|source| {
                source
                    .domain_conditions()
                    .iter()
                    .filter(|condition| keep_source_condition(condition))
                    .cloned()
            })
            .collect();
        Self {
            smooth,
            blocked,
            source_conditions,
        }
    }

    fn removable(&self, operand: &Expr) -> bool {
        self.smooth.iter().any(|candidate| candidate == operand)
            && !self.blocked.iter().any(|candidate| candidate == operand)
    }
}

fn classify_absolute_power(
    operand: &Expr,
    exponent: Option<i64>,
    order: u8,
    smooth: &mut Vec<Expr>,
    blocked: &mut Vec<Expr>,
) {
    let smooth_occurrence = exponent
        .is_some_and(|exponent| exponent > 0 && (exponent % 2 == 0 || exponent > i64::from(order)));
    if smooth_occurrence {
        smooth.push(operand.clone());
    } else {
        blocked.push(operand.clone());
    }
}

fn keep_condition(condition: &DomainCondition, value: &Expr, provenance: &Provenance) -> bool {
    match condition {
        DomainCondition::NonZero(operand) => {
            if let Some(argument) = absolute_argument(operand) {
                return !provenance.removable(argument)
                    || has_negative_power(value, operand)
                    || has_negative_power(value, argument);
            }
            if let Some(argument) = square_operand(operand) {
                let absolute = absolute(argument.clone());
                return !provenance.removable(argument)
                    || has_negative_power(value, operand)
                    || has_negative_power(value, argument)
                    || has_negative_power(value, &absolute);
            }
            true
        }
        DomainCondition::Predicate { name, args } => {
            let Some(base) = args.first() else {
                return true;
            };
            let predicate = name.as_ref();
            if predicate == RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                && args.len() == 1
                && square_operand(base).is_some()
            {
                return false;
            }
            if predicate == REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                && args.len() == 2
                && square_operand(base).is_some()
            {
                let operand = square_operand(base).expect("square base examined above");
                return !provenance.removable(operand) || rational_power_present(value, base);
            }
            true
        }
    }
}

fn contains_absolute(expr: &Expr) -> bool {
    any_node(expr, |node| absolute_argument(node).is_some())
}

fn needs_normalization(expr: &Expr) -> bool {
    any_node(expr, |node| {
        absolute_argument(node).is_some()
            || matches!(
                node.view(),
                ExprView::RationalPow { base, exponent }
                    if square_operand(base).is_some()
                        && exponent.denom().to_i32() == Some(2)
            )
    })
}

fn has_negative_power(expr: &Expr, base: &Expr) -> bool {
    any_node(expr, |node| match node.view() {
        ExprView::Pow {
            base: value,
            exponent,
        } => value == base && exponent.is_negative(),
        ExprView::RationalPow {
            base: value,
            exponent,
        } => value == base && exponent.is_negative(),
        _ => false,
    })
}

fn rational_power_present(expr: &Expr, base: &Expr) -> bool {
    any_node(expr, |node| {
        matches!(
            node.view(),
            ExprView::RationalPow { base: value, .. } if value == base
        )
    })
}

fn any_node(expr: &Expr, mut predicate: impl FnMut(&Expr) -> bool) -> bool {
    let mut pending = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = pending.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        if predicate(node) {
            return true;
        }
        pending.extend(node.children());
    }
    false
}

fn square_operand(expr: &Expr) -> Option<&Expr> {
    match expr.view() {
        ExprView::Pow { base, exponent } if exponent.to_i32() == Some(2) => Some(base),
        _ => None,
    }
}

fn absolute_argument(expr: &Expr) -> Option<&Expr> {
    match expr.view() {
        ExprView::Function { function, args }
            if matches!(function.name(), "Abs" | "abs") && args.len() == 1 =>
        {
            Some(&args[0])
        }
        _ => None,
    }
}

fn absolute_base(expr: &Expr) -> Option<&Expr> {
    absolute_argument(expr).or_else(|| match expr.view() {
        ExprView::Pow { base, .. } => absolute_argument(base),
        _ => None,
    })
}

fn absolute(operand: Expr) -> Expr {
    Expr::apply("Abs", [operand])
}

fn contains_imaginary_unit(expr: &Expr) -> bool {
    any_node(expr, |node| {
        matches!(
            node.view(),
            ExprView::Function { function, args }
                if function.name() == "I" && args.is_empty()
        )
    })
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_core::{DomainCondition, Expr};

    use super::{Provenance, normalize, realify};

    #[test]
    fn realifies_absolute_heads_to_real_square_roots() {
        let x = Expr::symbol("x");
        let source = Expr::apply("Abs", [x.clone()]);
        let square = Expr::pow(x, 2).unwrap();
        assert_eq!(realify(&source).unwrap(), Expr::apply("sqrt", [square]));
    }

    #[test]
    fn normalizes_removable_square_radicals_to_absolute_values() {
        let x = Expr::symbol("x");
        let square = Expr::pow(x.clone(), 2).unwrap();
        let radical =
            Expr::pow_rational(square.clone(), BigRational::new((-1).into(), 2.into())).unwrap();
        let entry = Expr::mul([Expr::integer(6), square, radical]);
        let objective = Expr::pow(Expr::apply("Abs", [x.clone()]), 3).unwrap();
        let provenance = Provenance::new(std::slice::from_ref(&objective), 2);
        let normalized = normalize(&entry, &provenance).unwrap();
        assert_eq!(
            normalized,
            Expr::mul([Expr::integer(6), Expr::apply("Abs", [x])])
        );
        assert!(normalized.domain_conditions().is_empty());
    }

    #[test]
    fn retains_kink_guards_for_non_smooth_source_occurrences() {
        let x = Expr::symbol("x");
        let absolute = Expr::apply("Abs", [x.clone()]);
        let guard = DomainCondition::predicate(
            "symrs::math::real_rational_power_domain",
            [
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::rational(-1, 2).unwrap(),
            ],
        );
        let entry = Expr::mul([Expr::integer(6), absolute.clone()]).with_domain_condition(guard);
        let objective = Expr::add([absolute.clone(), Expr::pow(absolute, 3).unwrap()]);
        let provenance = Provenance::new(std::slice::from_ref(&objective), 2);
        let normalized = normalize(&entry, &provenance).unwrap();
        assert!(!normalized.domain_conditions().is_empty());
    }

    #[test]
    fn keeps_nonpositive_and_malformed_square_power_guards() {
        let x = Expr::symbol("x");
        let square = Expr::pow(x.clone(), 2).unwrap();
        let zero_exponent = DomainCondition::predicate(
            "symrs::math::real_rational_power_domain",
            [square.clone(), Expr::rational(0, 1).unwrap()],
        );
        let malformed =
            DomainCondition::predicate("symrs::math::real_rational_power_domain", [square]);
        let objective = Expr::apply("Abs", [x.clone()])
            .with_conditions([zero_exponent.clone(), malformed.clone()]);
        let provenance = Provenance::new(std::slice::from_ref(&objective), 1);
        let normalized = normalize(&Expr::apply("Abs", [x]), &provenance).unwrap();
        assert!(normalized.domain_conditions().contains(&zero_exponent));
        assert!(normalized.domain_conditions().contains(&malformed));
    }

    #[test]
    fn rejects_nonreal_absolute_arguments() {
        let x = Expr::symbol("x");
        let imaginary = Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit);
        let source = Expr::pow(Expr::apply("Abs", [Expr::mul([imaginary, x])]), 3).unwrap();
        assert!(matches!(
            realify(&source),
            Err(super::SparseAdError::NonrealAbsolute(_))
        ));
    }
}
