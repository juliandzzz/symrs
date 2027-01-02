//! Radical isolation, squaring, and domain-guarded root filtering.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol, free_symbols, substitute};

use crate::math::simplify::branch_aware_simplify::simplify_real_branches;
use crate::math::simplify::radical_simplification::combine_fractional_powers;
use crate::math::simplify::{BridgeError, BridgeOptions, ExprFieldBridge};
use crate::math::{
    Assumptions, PolynomialUtilityOutcome, Predicate, PredicateDecision,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE, RationalFunction,
    coefficient_in_variable, polynomial_in_variable, radical_roots,
};

use super::exact::{condition_truth, negate, reality, sign};
use super::sets::SymbolicSet;
use super::{ExpressionBudget, SolveResult, TranscendentalLimits, TranscendentalSolveError};

pub(super) fn solve(
    residual: &Expr,
    var: &Symbol,
    assumptions: &Assumptions,
    limits: TranscendentalLimits,
) -> Option<SolveResult> {
    let normalized = combine_fractional_powers(&residual.without_conditions(), Some(assumptions))
        .without_conditions();
    if !has_var_radical(&normalized, var) || has_non_radical_var_function(&normalized, var) {
        return None;
    }
    Some(solve_inner(&normalized, var, assumptions, limits))
}

impl From<BridgeError> for TranscendentalSolveError {
    fn from(error: BridgeError) -> Self {
        match error {
            BridgeError::Cancelled(e) => Self::Cancelled(e),
            BridgeError::Limit { .. } => Self::ResourceLimit,
            BridgeError::Expression(_) | BridgeError::Rational(_) | BridgeError::OpaqueAtom(_) => {
                Self::UnsupportedEquation
            }
        }
    }
}

fn radical_bridge(var: &Symbol, limits: TranscendentalLimits) -> ExprFieldBridge {
    let mut bridge = ExprFieldBridge::new(BridgeOptions {
        max_nodes: Some(limits.max_nodes),
        ..Default::default()
    });
    // The unknown can vanish when terms cancel during squaring.
    bridge.reserve_symbols([var.clone()]);
    bridge
}

fn solve_inner(
    residual: &Expr,
    var: &Symbol,
    assumptions: &Assumptions,
    limits: TranscendentalLimits,
) -> SolveResult {
    let mut nonzero_guards: Vec<Expr> = Vec::new();
    let mut positive_guards: Vec<Expr> = Vec::new();
    let mut nonnegative_guards: Vec<Expr> = Vec::new();

    let mut current = clear_negative_square_roots(residual, var, &mut positive_guards)?;

    for _ in 0..limits.max_squaring_rounds {
        symrs_core::check_cancelled()?;
        current = combine_fractional_powers(&current, Some(assumptions)).without_conditions();
        current = expand(&current, limits)?;
        current = combine_fractional_powers(&current, Some(assumptions)).without_conditions();
        if current.node_count() > limits.max_nodes {
            return Err(TranscendentalSolveError::ResourceLimit);
        }
        let Some(radicand) = first_var_square_root(&current, var) else {
            break;
        };
        nonnegative_guards.push(radicand.clone());
        current = clear_rational_denominators(&current, var, &mut nonzero_guards, limits)?;
        current = combine_fractional_powers(&current, Some(assumptions)).without_conditions();
        current = expand(&current, limits)?;
        current = combine_fractional_powers(&current, Some(assumptions)).without_conditions();
        let (coeff_rad, rest) = split_linear_square_root(&current, &radicand)?;
        if coeff_rad.as_rational().is_some_and(Zero::is_zero) {
            current = rest;
            continue;
        }
        // A * sqrt(u) + B == 0  <=>  A^2 * u - B^2 == 0 and u >= 0 and -A * B >= 0.
        nonnegative_guards.push(Expr::mul([
            Expr::integer(-1),
            coeff_rad.clone(),
            rest.clone(),
        ]));
        let a_sq =
            Expr::pow(coeff_rad, 2).map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
        let b_sq = Expr::pow(rest, 2).map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
        current = Expr::add([Expr::mul([a_sq, radicand]), negate(b_sq)]);
    }

    current = combine_fractional_powers(&current, Some(assumptions));
    current = expand(&current, limits)?;
    current = combine_fractional_powers(&current, Some(assumptions));
    if first_var_square_root(&current, var).is_some() {
        return Err(TranscendentalSolveError::ResourceLimit);
    }
    if has_var_radical(&current, var) {
        return Err(TranscendentalSolveError::UnsupportedEquation);
    }

    let mut bridge = radical_bridge(var, limits);
    let protected = bridge.protect_expr_where(&current, |atom| !atom.contains_symbol(var))?;
    let rational = RationalFunction::from_expr_algebraic(&protected.without_conditions())
        .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
    let denom_expr = bridge.restore_expr(&rational.denominator().to_expr())?;
    if free_symbols(&denom_expr).contains(var)
        || !denom_expr.as_rational().is_some_and(|r| !r.is_zero())
    {
        nonzero_guards.push(denom_expr);
    }
    let poly_expr = rational.numerator().to_expr();
    let degree = match polynomial_in_variable(&poly_expr, var) {
        PolynomialUtilityOutcome::Value(Some(degree)) => degree,
        PolynomialUtilityOutcome::Value(None) => {
            return Err(TranscendentalSolveError::UndeterminedDomain);
        }
        _ => return Err(TranscendentalSolveError::UnsupportedEquation),
    };
    if degree == 0 {
        return Ok(SymbolicSet::Empty);
    }
    if degree > 4 {
        return Err(TranscendentalSolveError::UnsupportedPolynomial);
    }
    let mut coefficients = Vec::with_capacity((degree + 1) as usize);
    for power in 0..=degree {
        let coeff = match coefficient_in_variable(&poly_expr, var, power) {
            PolynomialUtilityOutcome::Value(value) => bridge.restore_expr(&value)?,
            _ => return Err(TranscendentalSolveError::UnsupportedEquation),
        };
        coefficients.push(coeff);
    }
    if let Some(leading) = coefficients.last()
        && !leading.as_rational().is_some_and(|r| !r.is_zero())
    {
        nonzero_guards.push(leading.clone());
    }
    let candidates =
        radical_roots(&coefficients).ok_or(TranscendentalSolveError::UnsupportedPolynomial)?;

    let mut accepted = Vec::new();
    for (raw_root, _) in candidates {
        symrs_core::check_cancelled()?;
        let root = simplify_candidate(&raw_root, assumptions);
        if reality(&root) == Some(false) {
            continue;
        }
        let Some(guarded) = filter_candidate(
            &root,
            residual,
            var,
            &nonzero_guards,
            &positive_guards,
            &nonnegative_guards,
            assumptions,
        ) else {
            continue;
        };
        accepted.push(guarded);
    }
    Ok(SymbolicSet::finite(accepted))
}

fn simplify_candidate(expr: &Expr, assumptions: &Assumptions) -> Expr {
    let real_powers = convert_real_principal_powers(expr);
    let combined = combine_fractional_powers(&real_powers, Some(assumptions));
    simplify_real_branches(&combined, assumptions)
}

fn convert_real_principal_powers(expr: &Expr) -> Expr {
    match expr.view() {
        ExprView::Function {
            function,
            args: [base, exponent],
        } if function.name() == "principal_power" => {
            let base = convert_real_principal_powers(base);
            // Unlike even roots, real odd roots admit negative bases where the principal value is complex.
            if let Some(r) = exponent.as_rational()
                && (r.is_integer()
                    || !r.denom().bit(0)
                    || matches!(sign(&base), Some(Ordering::Equal | Ordering::Greater)))
                && let Ok(power) = Expr::pow_rational(base, r.clone())
            {
                return power.with_conditions(expr.domain_conditions().iter().cloned());
            }
            expr.clone()
        }
        ExprView::Add(terms) => Expr::add(terms.iter().map(convert_real_principal_powers))
            .with_conditions(expr.domain_conditions().iter().cloned()),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(convert_real_principal_powers))
            .with_conditions(expr.domain_conditions().iter().cloned()),
        ExprView::Pow { base, exponent } => {
            Expr::pow(convert_real_principal_powers(base), exponent.clone())
                .map(|v| v.with_conditions(expr.domain_conditions().iter().cloned()))
                .unwrap_or_else(|_| expr.clone())
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(convert_real_principal_powers(base), exponent.clone())
                .map(|v| v.with_conditions(expr.domain_conditions().iter().cloned()))
                .unwrap_or_else(|_| expr.clone())
        }
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter().map(convert_real_principal_powers),
        )
        .with_conditions(expr.domain_conditions().iter().cloned()),
        _ => expr.clone(),
    }
}

fn filter_candidate(
    root: &Expr,
    original_residual: &Expr,
    var: &Symbol,
    nonzero_guards: &[Expr],
    positive_guards: &[Expr],
    nonnegative_guards: &[Expr],
    assumptions: &Assumptions,
) -> Option<Expr> {
    let mut binding = HashMap::new();
    binding.insert(Expr::symbol(var.name()), root.without_conditions());
    let mut pending_conditions = BTreeSet::new();

    for guard_expr in nonzero_guards {
        let evaluated = evaluate_guard_expr(guard_expr, &binding, assumptions)?;
        let condition = DomainCondition::NonZero(evaluated);
        match decide_condition(&condition, assumptions) {
            Some(false) => return None,
            Some(true) => {}
            None => {
                pending_conditions.insert(condition);
            }
        }
    }
    for guard_expr in positive_guards {
        let evaluated = evaluate_guard_expr(guard_expr, &binding, assumptions)?;
        let condition = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [evaluated]);
        match decide_condition(&condition, assumptions) {
            Some(false) => return None,
            Some(true) => {}
            None => {
                pending_conditions.insert(condition);
            }
        }
    }
    for guard_expr in nonnegative_guards {
        let evaluated = evaluate_guard_expr(guard_expr, &binding, assumptions)?;
        let condition = DomainCondition::predicate(REAL_NONNEGATIVE_DOMAIN_PREDICATE, [evaluated]);
        match decide_condition(&condition, assumptions) {
            Some(false) => return None,
            Some(true) => {}
            None => {
                pending_conditions.insert(condition);
            }
        }
    }
    if let Ok(residual_at_root) = substitute(original_residual, &binding) {
        let simplified = simplify_candidate(&residual_at_root, assumptions);
        if matches!(sign(&simplified), Some(Ordering::Less | Ordering::Greater)) {
            return None;
        }
    }
    Some(root.with_conditions(pending_conditions))
}

fn evaluate_guard_expr(
    expr: &Expr,
    binding: &HashMap<Expr, Expr>,
    assumptions: &Assumptions,
) -> Option<Expr> {
    let substituted = substitute(expr, binding).ok()?;
    let simplified = simplify_candidate(&substituted, assumptions);
    let stripped = simplified.without_conditions();
    if let Ok(rf) = RationalFunction::from_expr_algebraic(&stripped)
        && let Ok(cancelled) = rf.to_expr()
        && cancelled.node_count() <= stripped.node_count()
    {
        return Some(cancelled.without_conditions());
    }
    Some(stripped)
}

fn decide_condition(condition: &DomainCondition, assumptions: &Assumptions) -> Option<bool> {
    let native = match condition {
        DomainCondition::NonZero(value) => {
            assumptions.decide(&Predicate::not_equal(value.clone(), Expr::integer(0)))
        }
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [value]) => {
                assumptions.decide(&Predicate::positive(value.clone()))
            }
            ("symrs::math::real_nonnegative" | "real.nonnegative", [value]) => {
                assumptions.decide(&Predicate::nonnegative(value.clone()))
            }
            _ => assumptions.decide_domain_condition(condition),
        },
    };
    match native {
        PredicateDecision::True => return Some(true),
        PredicateDecision::False => return Some(false),
        PredicateDecision::Unknown => {}
    }
    if let DomainCondition::Predicate { name, args } = condition
        && name.as_ref() == REAL_NONNEGATIVE_DOMAIN_PREDICATE
        && let [value] = args.as_ref()
        && let Some(ordering) = sign(value)
    {
        return Some(ordering != Ordering::Less);
    }
    condition_truth(condition)
}

fn clear_negative_square_roots(
    expr: &Expr,
    var: &Symbol,
    positive_guards: &mut Vec<Expr>,
) -> Result<Expr, TranscendentalSolveError> {
    let mut neg_powers = BTreeMap::<Expr, BigInt>::new();
    collect_negative_half_powers(expr, var, &mut neg_powers);
    if neg_powers.is_empty() {
        return Ok(expr.clone());
    }
    let mut multipliers = Vec::with_capacity(neg_powers.len());
    for (base, neg_odd_num) in neg_powers {
        symrs_core::check_cancelled()?;
        positive_guards.push(base.clone());
        let power = Expr::pow_rational(base, BigRational::new(neg_odd_num, 2.into()))
            .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
        multipliers.push(power);
    }
    let factor = Expr::mul(multipliers);
    let terms: Vec<Expr> = match expr.view() {
        ExprView::Add(items) => items
            .iter()
            .map(|item| Expr::mul([item.clone(), factor.clone()]))
            .collect(),
        _ => vec![Expr::mul([expr.clone(), factor])],
    };
    Ok(combine_fractional_powers(&Expr::add(terms), None).without_conditions())
}

fn collect_negative_half_powers(expr: &Expr, var: &Symbol, out: &mut BTreeMap<Expr, BigInt>) {
    expr.visit_unique(|node| {
        if let ExprView::RationalPow { base, exponent } = node.view()
            && exponent.denom() == &BigInt::from(2u8)
            && exponent.numer().is_negative()
            && free_symbols(base).contains(var)
        {
            let needed = -exponent.numer();
            let key = base.without_conditions();
            let entry = out.entry(key).or_insert_with(|| needed.clone());
            if needed > *entry {
                *entry = needed;
            }
        }
    });
}

fn clear_rational_denominators(
    expr: &Expr,
    var: &Symbol,
    nonzero_guards: &mut Vec<Expr>,
    limits: TranscendentalLimits,
) -> Result<Expr, TranscendentalSolveError> {
    let mut has_var_neg_int_pow = false;
    expr.visit_unique(|node| {
        if let ExprView::Pow { base, exponent } = node.view()
            && exponent.is_negative()
            && free_symbols(base).contains(var)
        {
            has_var_neg_int_pow = true;
        }
    });
    if !has_var_neg_int_pow {
        return Ok(expr.clone());
    }
    let mut bridge = radical_bridge(var, limits);
    let protected = bridge.protect_expr(expr)?;
    let rational = RationalFunction::from_expr_algebraic(&protected.without_conditions())
        .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
    let denom = bridge.restore_expr(&rational.denominator().to_expr())?;
    if free_symbols(&denom).contains(var) {
        nonzero_guards.push(denom);
    }
    Ok(bridge.restore_expr(&rational.numerator().to_expr())?)
}

fn has_var_radical(expr: &Expr, var: &Symbol) -> bool {
    let mut found = false;
    expr.visit_unique(|node| {
        if matches!(node.view(), ExprView::RationalPow { base, .. } if free_symbols(base).contains(var))
            || matches!(node.view(), ExprView::Function { function, args: [arg] } if matches!(function.name(), "sqrt" | "Sqrt") && free_symbols(arg).contains(var))
        {
            found = true;
        }
    });
    found
}

fn has_non_radical_var_function(expr: &Expr, var: &Symbol) -> bool {
    let mut found = false;
    expr.visit_unique(|node| {
        if let ExprView::Function { function, args } = node.view()
            && !matches!(function.name(), "sqrt" | "Sqrt")
            && args.iter().any(|arg| free_symbols(arg).contains(var))
        {
            found = true;
        }
    });
    found
}

fn first_var_square_root(expr: &Expr, var: &Symbol) -> Option<Expr> {
    let mut found = None;
    expr.visit_unique(|node| {
        if found.is_some() {
            return;
        }
        match node.view() {
            ExprView::RationalPow { base, exponent }
                if exponent.denom() == &BigInt::from(2u8) && free_symbols(base).contains(var) =>
            {
                found = Some(base.without_conditions());
            }
            ExprView::Function {
                function,
                args: [arg],
            } if matches!(function.name(), "sqrt" | "Sqrt") && free_symbols(arg).contains(var) => {
                found = Some(arg.without_conditions());
            }
            _ => {}
        }
    });
    found
}

fn split_linear_square_root(
    expr: &Expr,
    radicand: &Expr,
) -> Result<(Expr, Expr), TranscendentalSolveError> {
    let terms: Vec<&Expr> = match expr.view() {
        ExprView::Add(items) => items.iter().collect(),
        _ => vec![expr],
    };
    let mut with_rad = Vec::new();
    let mut without_rad = Vec::new();
    for term in terms {
        symrs_core::check_cancelled()?;
        let (power_count, cofactor) = extract_square_root_factor(term, radicand)?;
        match power_count {
            0 => without_rad.push(cofactor),
            1 => with_rad.push(cofactor),
            _ => return Err(TranscendentalSolveError::UnsupportedEquation),
        }
    }
    Ok((Expr::add(with_rad), Expr::add(without_rad)))
}

fn extract_square_root_factor(
    term: &Expr,
    radicand: &Expr,
) -> Result<(i64, Expr), TranscendentalSolveError> {
    let factors: Vec<&Expr> = match term.view() {
        ExprView::Mul(items) => items.iter().collect(),
        _ => vec![term],
    };
    let mut odd_half_count: i64 = 0;
    let mut extra_int_power = BigInt::zero();
    let mut others = Vec::new();
    for factor in factors {
        symrs_core::check_cancelled()?;
        match factor.view() {
            ExprView::RationalPow { base, exponent }
                if base.without_conditions() == *radicand
                    && exponent.denom() == &BigInt::from(2u8) =>
            {
                let numer = exponent.numer();
                if numer.is_negative() {
                    return Err(TranscendentalSolveError::UnsupportedEquation);
                }
                let quotient = numer / 2;
                extra_int_power += quotient;
                odd_half_count += 1;
            }
            ExprView::Function {
                function,
                args: [arg],
            } if matches!(function.name(), "sqrt" | "Sqrt")
                && arg.without_conditions() == *radicand =>
            {
                odd_half_count += 1;
            }
            _ => {
                if contains_square_root(factor, radicand) {
                    return Err(TranscendentalSolveError::UnsupportedEquation);
                }
                others.push(factor.clone());
            }
        }
    }
    let full_pairs = odd_half_count / 2;
    extra_int_power += BigInt::from(full_pairs);
    let rem_half = odd_half_count % 2;
    if !extra_int_power.is_zero() {
        others.push(
            Expr::pow(radicand.clone(), extra_int_power)
                .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?,
        );
    }
    Ok((rem_half, Expr::mul(others)))
}

fn contains_square_root(expr: &Expr, radicand: &Expr) -> bool {
    let mut found = false;
    expr.visit_unique(|node| {
        if matches!(node.view(), ExprView::RationalPow { base, .. } if base.without_conditions() == *radicand)
            || matches!(node.view(), ExprView::Function { function, args: [arg] } if matches!(function.name(), "sqrt" | "Sqrt") && arg.without_conditions() == *radicand)
        {
            found = true;
        }
    });
    found
}

fn expand(expr: &Expr, limits: TranscendentalLimits) -> Result<Expr, TranscendentalSolveError> {
    ExpressionBudget::new(limits).check(expr, 0, true)?;
    let expanded = expand_node(expr, limits.max_expansion_terms)?;
    if expanded.node_count() > limits.max_nodes {
        return Err(TranscendentalSolveError::ResourceLimit);
    }
    Ok(expanded)
}

fn expansion_buffer(
    size: Option<usize>,
    limit: usize,
) -> Result<Vec<Expr>, TranscendentalSolveError> {
    let count = size
        .filter(|&count| count <= limit)
        .ok_or(TranscendentalSolveError::ResourceLimit)?;
    let mut terms = Vec::new();
    terms
        .try_reserve_exact(count)
        .map_err(|_| TranscendentalSolveError::ResourceLimit)?;
    Ok(terms)
}

fn expand_node(expr: &Expr, limit: usize) -> Result<Expr, TranscendentalSolveError> {
    symrs_core::check_cancelled()?;
    match expr.view() {
        ExprView::Add(terms) => {
            let expanded = terms
                .iter()
                .map(|term| expand_node(term, limit))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Expr::add(expanded))
        }
        ExprView::Mul(factors) => {
            let mut acc = vec![Expr::integer(1)];
            for factor in factors {
                let expanded = expand_node(factor, limit)?;
                let pieces = match expanded.view() {
                    ExprView::Add(items) => items,
                    _ => std::slice::from_ref(&expanded),
                };
                let mut next = expansion_buffer(acc.len().checked_mul(pieces.len()), limit)?;
                for left in &acc {
                    for right in pieces {
                        symrs_core::check_cancelled()?;
                        next.push(Expr::mul([left.clone(), right.clone()]));
                    }
                }
                acc = next;
            }
            Ok(Expr::add(acc))
        }
        ExprView::Pow { base, exponent } if exponent == &BigInt::from(2u8) => {
            let expanded_base = expand_node(base, limit)?;
            if let ExprView::Add(items) = expanded_base.view() {
                let count = items
                    .len()
                    .checked_add(1)
                    .and_then(|next| items.len().checked_mul(next))
                    .map(|n| n / 2);
                let mut terms = expansion_buffer(count, limit)?;
                for (i, left) in items.iter().enumerate() {
                    let sq = Expr::pow(left.clone(), 2)
                        .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
                    terms.push(sq);
                    for right in &items[i + 1..] {
                        symrs_core::check_cancelled()?;
                        terms.push(Expr::mul([Expr::integer(2), left.clone(), right.clone()]));
                    }
                }
                return Ok(Expr::add(terms));
            }
            Expr::pow(expanded_base, 2).map_err(|_| TranscendentalSolveError::UnsupportedEquation)
        }
        _ => Ok(expr.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_negative_principal_cube_root_does_not_become_a_real_candidate() {
        let root = Expr::apply(
            "principal_power",
            [Expr::integer(-8), Expr::rational(1, 3).unwrap()],
        );
        let candidate = simplify_candidate(&root, &Assumptions::new());
        assert_eq!(reality(&candidate), Some(false));
    }

    #[test]
    fn radical_coefficients_never_capture_user_symbols() {
        let x = Symbol::new("x");
        let a = Expr::symbol("__rad_atom_0");
        let b = Expr::symbol("__symrs_atom_0");
        let parameter = Expr::apply("f", [Expr::symbol("t")]);
        let radicand = Expr::add([
            Expr::from(x.clone()),
            a.clone(),
            b.clone(),
            parameter.clone(),
        ]);
        let root = Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into())).unwrap();
        let limits = TranscendentalLimits::default();
        let solutions = solve(&(&root - 1), &x, &Assumptions::new(), limits)
            .unwrap()
            .unwrap();
        let SymbolicSet::Finite(values) = solutions else {
            panic!("expected a finite root")
        };
        assert_eq!(values.len(), 1);
        assert_eq!(
            expand(&values[0].without_conditions(), limits).unwrap(),
            Expr::add([Expr::integer(1), -a.clone(), -b.clone(), -parameter])
        );

        let denominator = Expr::from(x.clone());
        let numerator = Expr::add([a, b, root]);
        let quotient = numerator.div(&denominator).unwrap();
        let mut guards = Vec::new();
        let cleared = clear_rational_denominators(&quotient, &x, &mut guards, limits).unwrap();
        assert_eq!(cleared.without_conditions(), numerator.without_conditions());
        assert_eq!(guards, [denominator]);
    }

    #[test]
    fn distributive_expansion_uses_a_checked_term_budget() {
        let sum = Expr::add((0..12).map(|i| Expr::symbol(format!("x{i}"))));
        let square = Expr::pow(sum, 2).unwrap();
        let limits = TranscendentalLimits::unbounded();
        assert_eq!(
            expand(&square, limits.with_max_expansion_terms(77)),
            Err(TranscendentalSolveError::ResourceLimit)
        );
        let expanded = expand(&square, limits.with_max_expansion_terms(78)).unwrap();
        assert!(matches!(expanded.view(), ExprView::Add(terms) if terms.len() == 78));
        assert!(matches!(
            expansion_buffer(Some(usize::MAX), usize::MAX),
            Err(TranscendentalSolveError::ResourceLimit)
        ));
    }
}
