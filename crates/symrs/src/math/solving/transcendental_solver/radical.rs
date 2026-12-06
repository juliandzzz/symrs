//! Radical isolation, squaring, and domain-guarded root filtering.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol, free_symbols, substitute};

use crate::math::simplify::branch_aware_simplify::simplify_real_branches;
use crate::math::simplify::radical_simplification::combine_fractional_powers;
use crate::math::{
    Assumptions, PolynomialUtilityOutcome, Predicate, PredicateDecision,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE, RationalFunction,
    coefficient_in_variable, polynomial_in_variable, radical_roots,
};

use super::exact::{condition_truth, negate, reality, sign};
use super::sets::SymbolicSet;
use super::{SolveResult, TranscendentalSolveError};

const MAX_SQUARING_ROUNDS: usize = 3;
const MAX_RADICAL_NODES: usize = 512;

pub(super) fn solve(
    residual: &Expr,
    var: &Symbol,
    assumptions: &Assumptions,
) -> Option<SolveResult> {
    let normalized = combine_fractional_powers(&residual.without_conditions(), Some(assumptions))
        .without_conditions();
    if !has_var_radical(&normalized, var) || has_non_radical_var_function(&normalized, var) {
        return None;
    }
    Some(solve_inner(&normalized, var, assumptions))
}

fn solve_inner(residual: &Expr, var: &Symbol, assumptions: &Assumptions) -> SolveResult {
    let mut nonzero_guards: Vec<Expr> = Vec::new();
    let mut positive_guards: Vec<Expr> = Vec::new();
    let mut nonnegative_guards: Vec<Expr> = Vec::new();

    let mut current = clear_negative_square_roots(residual, var, &mut positive_guards)?;

    for _ in 0..MAX_SQUARING_ROUNDS {
        current = combine_fractional_powers(&current, Some(assumptions)).without_conditions();
        current = expand_small(&current)?;
        current = combine_fractional_powers(&current, Some(assumptions)).without_conditions();
        if current.node_count() > MAX_RADICAL_NODES {
            return Err(TranscendentalSolveError::ResourceLimit);
        }
        let Some(radicand) = first_var_square_root(&current, var) else {
            break;
        };
        nonnegative_guards.push(radicand.clone());
        current = clear_rational_denominators(&current, var, &mut nonzero_guards)?;
        current = combine_fractional_powers(&current, Some(assumptions)).without_conditions();
        current = expand_small(&current)?;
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
    current = expand_small(&current)?;
    current = combine_fractional_powers(&current, Some(assumptions));
    if has_var_radical(&current, var) {
        return Err(TranscendentalSolveError::UnsupportedEquation);
    }

    let (protected, atoms) = protect_var_free_atoms(&current, var);
    let rational = RationalFunction::from_expr_algebraic(&protected.without_conditions())
        .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
    let denom_expr = restore_atoms(&rational.denominator().to_expr(), &atoms)?;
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
            PolynomialUtilityOutcome::Value(value) => restore_atoms(&value, &atoms)?,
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
            if let Some(r) = exponent.as_rational()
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
    let (protected, atoms) = protect_all_radicals_and_functions(expr);
    let rational = RationalFunction::from_expr_algebraic(&protected.without_conditions())
        .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
    let denom = restore_atoms(&rational.denominator().to_expr(), &atoms)?;
    if free_symbols(&denom).contains(var) {
        nonzero_guards.push(denom);
    }
    restore_atoms(&rational.numerator().to_expr(), &atoms)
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

fn expand_small(expr: &Expr) -> Result<Expr, TranscendentalSolveError> {
    if expr.node_count() > MAX_RADICAL_NODES {
        return Err(TranscendentalSolveError::ResourceLimit);
    }
    match expr.view() {
        ExprView::Add(terms) => {
            let expanded = terms
                .iter()
                .map(expand_small)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Expr::add(expanded))
        }
        ExprView::Mul(factors) => {
            let mut acc = vec![Expr::integer(1)];
            for factor in factors {
                let expanded = expand_small(factor)?;
                let pieces: Vec<Expr> = match expanded.view() {
                    ExprView::Add(items) => items.to_vec(),
                    _ => vec![expanded],
                };
                if acc.len().saturating_mul(pieces.len()) > 64 {
                    return Ok(expr.clone());
                }
                let mut next = Vec::with_capacity(acc.len() * pieces.len());
                for left in &acc {
                    for right in &pieces {
                        next.push(Expr::mul([left.clone(), right.clone()]));
                    }
                }
                acc = next;
            }
            Ok(Expr::add(acc))
        }
        ExprView::Pow { base, exponent } if exponent == &BigInt::from(2u8) => {
            let expanded_base = expand_small(base)?;
            if let ExprView::Add(items) = expanded_base.view() {
                if items.len() > 8 {
                    return Ok(expr.clone());
                }
                let mut terms = Vec::with_capacity(items.len() * (items.len() + 1) / 2);
                for (i, left) in items.iter().enumerate() {
                    let sq = Expr::pow(left.clone(), 2)
                        .map_err(|_| TranscendentalSolveError::UnsupportedEquation)?;
                    terms.push(sq);
                    for right in &items[i + 1..] {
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

fn protect_var_free_atoms(expr: &Expr, var: &Symbol) -> (Expr, Vec<(Symbol, Expr)>) {
    let mut atoms = Vec::new();
    let protected = protect_node(expr, &mut atoms, |node| {
        matches!(
            node.view(),
            ExprView::Function { .. } | ExprView::RationalPow { .. }
        ) && !free_symbols(node).contains(var)
    });
    (protected, atoms)
}

fn protect_all_radicals_and_functions(expr: &Expr) -> (Expr, Vec<(Symbol, Expr)>) {
    let mut atoms = Vec::new();
    let protected = protect_node(expr, &mut atoms, |node| {
        matches!(
            node.view(),
            ExprView::Function { .. } | ExprView::RationalPow { .. }
        )
    });
    (protected, atoms)
}

fn protect_node(
    expr: &Expr,
    atoms: &mut Vec<(Symbol, Expr)>,
    should_protect: impl Copy + Fn(&Expr) -> bool,
) -> Expr {
    if should_protect(expr) {
        let key = expr.without_conditions();
        if let Some((existing, _)) = atoms.iter().find(|(_, value)| *value == key) {
            return Expr::symbol(existing.name());
        }
        let symbol = Symbol::new(format!("__rad_atom_{}", atoms.len()));
        atoms.push((symbol.clone(), key));
        return Expr::symbol(symbol.name());
    }
    match expr.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| protect_node(term, atoms, should_protect)),
        ),
        ExprView::Mul(factors) => Expr::mul(
            factors
                .iter()
                .map(|factor| protect_node(factor, atoms, should_protect)),
        ),
        ExprView::Pow { base, exponent } => {
            Expr::pow(protect_node(base, atoms, should_protect), exponent.clone())
                .unwrap_or_else(|_| expr.clone())
        }
        _ => expr.clone(),
    }
}

fn restore_atoms(expr: &Expr, atoms: &[(Symbol, Expr)]) -> Result<Expr, TranscendentalSolveError> {
    if atoms.is_empty() {
        return Ok(expr.clone());
    }
    let mapping: HashMap<Expr, Expr> = atoms
        .iter()
        .map(|(symbol, value)| (Expr::symbol(symbol.name()), value.clone()))
        .collect();
    substitute(expr, &mapping).map_err(|_| TranscendentalSolveError::UnsupportedEquation)
}
