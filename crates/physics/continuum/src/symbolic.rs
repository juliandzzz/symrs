use num_bigint::Sign;
use symrs::math::simplify::{BridgeError, ExprFieldBridge};
use symrs::math::{TrigIdentityError, TrigIdentityGoal, trig_identity};
use symrs::simplification::trigsimp;
use symrs::simplify_full;
use symrs_core::{Cancelled, Expr, ExprError, ExprView, check_cancelled_now, expand};
use thiserror::Error;

pub(crate) use symrs::math::differentiate_with_symbolic_functions as diff;
pub(crate) use symrs_core::int as integer;

/// A failed symbolic reduction is distinct from an inconclusive identity test.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum NormalizationError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Field(#[from] BridgeError),
    #[error(transparent)]
    Trigonometric(#[from] TrigIdentityError),
}

pub(crate) fn ratio(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("fixed nonzero rational denominator")
}

/// A true result certifies identity on the source domain; false is inconclusive.
pub(crate) fn is_zero(expression: &Expr) -> Result<bool, NormalizationError> {
    Ok(normalize(expression)?.is_zero())
}

pub(crate) fn normalize(expression: &Expr) -> Result<Expr, NormalizationError> {
    check_cancelled_now()?;
    if expression.is_zero() || expression.children().is_empty() {
        return Ok(expression.clone());
    }
    let expanded = expand(expression)?;
    check_cancelled_now()?;
    if expanded.is_zero() || !needs_analytic_reduction(&expanded) {
        return Ok(expanded);
    }
    let reduced = expand(&trigsimp(&expanded))?;
    if reduced.is_zero() || rational_identity(&reduced)? {
        return Ok(certified_zero(expression, &reduced));
    }
    let power_reduction = trig_identity(&expanded, TrigIdentityGoal::PowerReduction)?;
    if power_reduction.rewrites != 0 {
        let reduced_powers = expand(&power_reduction.expression)?;
        if reduced_powers.is_zero() || rational_identity(&reduced_powers)? {
            return Ok(certified_zero(expression, &reduced_powers));
        }
    }
    let simplified = expand(&simplify_full(&reduced, None))?;
    check_cancelled_now()?;
    if simplified.is_zero() || (simplified != reduced && rational_identity(&simplified)?) {
        Ok(certified_zero(expression, &simplified))
    } else {
        Ok(simplified.with_conditions(expression.domain_conditions().iter().cloned()))
    }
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

fn rational_identity(expression: &Expr) -> Result<bool, BridgeError> {
    if !expression.subexprs().any(|node| {
        matches!(node.view(), ExprView::Pow { exponent, .. } if exponent.sign() == Sign::Minus)
    }) {
        return Ok(false);
    }
    // A formal zero holds for arbitrary values of the opaque atoms.
    Ok(ExprFieldBridge::default()
        .intern_expr(expression)?
        .is_zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certifies_rational_identities_in_opaque_atoms_without_dropping_guards()
    -> Result<(), NormalizationError> {
        let x = Expr::symbol("x");
        let exp = Expr::apply("exp", [x]);
        let binomial = &exp + 1;
        let expected = 1 - integer(1).div(&binomial)?;
        let source = exp.div(&binomial)? - &expected;
        let reduced = normalize(&source)?;
        assert!(reduced.is_zero(), "{reduced}");
        assert_eq!(reduced.domain_conditions(), source.domain_conditions());
        assert!(!is_zero(&(source + 1))?);
        Ok(())
    }

    #[test]
    fn generated_atoms_do_not_alias_user_symbols() -> Result<(), NormalizationError> {
        let exp = Expr::apply("exp", [Expr::symbol("x")]);
        for name in ["@continuum.atom:0", "__symrs_atom_0"] {
            let source = (&exp - Expr::symbol(name)).div(&(&exp + 1))?;
            assert!(!is_zero(&source)?);
        }
        Ok(())
    }

    #[test]
    fn expansion_exposes_undefined_denominators() {
        let x = Expr::symbol("x");
        let denominator = &x * (&x + 1) - &x * &x - &x;
        let source = denominator.pow_i64(-1).unwrap();
        assert_eq!(
            normalize(&source),
            Err(NormalizationError::Expression(
                ExprError::UndefinedZeroPower
            ))
        );
    }

    #[test]
    fn cancellation_is_not_an_inconclusive_identity() {
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || is_zero(&integer(0)));
        assert!(matches!(result, Err(NormalizationError::Cancelled(_))));
    }

    #[test]
    fn certifies_a_symbolically_weighted_pythagorean_identity() -> Result<(), NormalizationError> {
        let theta = Expr::symbol("theta");
        let weight = Expr::symbol("k") * Expr::symbol("amplitude").pow_i64(2)?;
        let sin = Expr::apply("sin", [theta.clone()]);
        let cos = Expr::apply("cos", [theta]);
        assert!(is_zero(
            &(-&weight + &weight * sin.pow_i64(2)? + &weight * cos.pow_i64(2)?)
        )?);
        Ok(())
    }
}
