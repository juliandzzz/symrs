use std::collections::HashMap;

use num_bigint::Sign;
use symrs::math::{TrigIdentityGoal, trig_identity};
use symrs::{TransformCandidate, check_transform_candidate, simplify_full, trigsimp};
use symrs_core::{Expr, ExprView, Symbol, expand, free_symbols, substitute};

pub(crate) use symrs::math::differentiate_with_symbolic_functions as diff;
pub(crate) use symrs_core::int as integer;

pub(crate) fn ratio(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("fixed nonzero rational denominator")
}

/// Success certifies identity on the source domain; failure is inconclusive.
pub(crate) fn is_zero(expression: &Expr) -> bool {
    normalize(expression).is_zero()
}

pub(crate) fn normalize(expression: &Expr) -> Expr {
    if expression.is_zero() || expression.children().is_empty() {
        return expression.clone();
    }
    let expanded = expand_or_same(expression);
    if expanded.is_zero() || !needs_analytic_reduction(&expanded) {
        return expanded;
    }
    let reduced = expand_or_same(&trigsimp(&expanded));
    if reduced.is_zero() || rational_identity(&reduced) {
        return certified_zero(expression, &reduced);
    }
    if let Ok(power_reduction) = trig_identity(&expanded, TrigIdentityGoal::PowerReduction)
        && power_reduction.rewrites != 0
    {
        let reduced_powers = expand_or_same(&power_reduction.expression);
        if reduced_powers.is_zero() || rational_identity(&reduced_powers) {
            return certified_zero(expression, &reduced_powers);
        }
    }
    let simplified = expand_or_same(&simplify_full(&reduced, None));
    if simplified.is_zero() || (simplified != reduced && rational_identity(&simplified)) {
        certified_zero(expression, &simplified)
    } else {
        simplified.with_conditions(expression.domain_conditions().iter().cloned())
    }
}

fn expand_or_same(expression: &Expr) -> Expr {
    expand(expression).unwrap_or_else(|_| expression.clone())
}

fn certified_zero(source: &Expr, proof: &Expr) -> Expr {
    integer(0).with_conditions(
        source
            .domain_conditions()
            .iter()
            .chain(proof.domain_conditions())
            .cloned(),
    )
}

fn needs_analytic_reduction(expression: &Expr) -> bool {
    let mut pending = vec![expression];
    while let Some(node) = pending.pop() {
        match node.view() {
            ExprView::RationalPow { .. } | ExprView::Function { .. } => return true,
            ExprView::Pow { exponent, .. } if exponent.sign() == Sign::Minus => return true,
            _ => pending.extend(node.children()),
        }
    }
    false
}

fn rational_identity(expression: &Expr) -> bool {
    if !expression.subexprs().any(|node| {
        matches!(node.view(), ExprView::Pow { exponent, .. } if exponent.sign() == Sign::Minus)
    }) {
        return false;
    }

    // Prove the identity for arbitrary formal values of the opaque atoms.
    // Rebuilding regenerates denominator guards; the caller retains original guards.
    let formal = expression.without_conditions();
    let mut names = free_symbols(&formal);
    #[expect(
        clippy::mutable_key_type,
        reason = "Expr only memoizes its structural hash; value equality is immutable"
    )]
    let mut atoms = HashMap::new();
    let mut index = 0;
    formal.visit_unique(|node| {
        if matches!(
            node.view(),
            ExprView::Function { .. } | ExprView::RationalPow { .. }
        ) {
            atoms.entry(node.clone()).or_insert_with(|| {
                loop {
                    let symbol = Symbol::new(format!("@continuum.atom:{index}"));
                    index += 1;
                    if names.insert(symbol.clone()) {
                        break Expr::symbol(symbol.name());
                    }
                }
            });
        }
    });
    let Ok(lifted) = substitute(&formal, &atoms).and_then(|value| expand(&value)) else {
        return false;
    };
    let candidate = TransformCandidate::new(
        lifted.clone(),
        integer(0),
        lifted.domain_conditions().iter().cloned(),
    );
    check_transform_candidate(&candidate).is_ok()
}

#[cfg(test)]
mod tests {
    use symrs_core::ExprError;

    use super::*;

    #[test]
    fn certifies_rational_identities_in_opaque_atoms_without_dropping_guards()
    -> Result<(), ExprError> {
        let x = Expr::symbol("x");
        let exp = Expr::apply("exp", [x]);
        let binomial = &exp + 1;
        let expected = 1 - integer(1).div(&binomial)?;
        let source = exp.div(&binomial)? - &expected;
        let reduced = normalize(&source);
        assert!(reduced.is_zero(), "{reduced}");
        assert_eq!(reduced.domain_conditions(), source.domain_conditions());
        assert!(!is_zero(&(source + 1)));
        Ok(())
    }

    #[test]
    fn generated_atoms_do_not_alias_user_symbols() -> Result<(), ExprError> {
        let exp = Expr::apply("exp", [Expr::symbol("x")]);
        let user = Expr::symbol("@continuum.atom:0");
        let source = (&exp - user).div(&(&exp + 1))?;
        assert!(!is_zero(&source));
        Ok(())
    }

    #[test]
    fn certifies_a_symbolically_weighted_pythagorean_identity() -> Result<(), ExprError> {
        let theta = Expr::symbol("theta");
        let weight = Expr::symbol("k") * Expr::symbol("amplitude").pow_i64(2)?;
        let sin = Expr::apply("sin", [theta.clone()]);
        let cos = Expr::apply("cos", [theta]);
        assert!(is_zero(
            &(-&weight + &weight * sin.pow_i64(2)? + &weight * cos.pow_i64(2)?)
        ));
        Ok(())
    }
}
