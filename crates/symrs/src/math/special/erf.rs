use num_traits::Zero;

use crate::{DomainCondition, Expr};

/// Predicate attached to symbolic real error-function arguments.
///
/// It means that the argument is defined and real. The current API does not
/// assert or implement complex analytic continuation.
pub const REAL_ERF_DOMAIN_PREDICATE: &str = "symrs::math::real_erf_domain";

/// Constructs the supported real error-function expression.
///
/// The exact value erf(0) = 0 is evaluated. Other exact and symbolic inputs
/// remain as lowercase erf function applications; symbolic arguments carry
/// REAL_ERF_DOMAIN_PREDICATE. No nonzero special values are evaluated here;
/// differentiation is handled by `calculus::differentiate`, which emits the
/// exact 2/sqrt(pi) * exp(-x^2) rule with the real-erf domain condition.
pub fn erf(argument: Expr) -> Expr {
    if argument.as_rational().is_some_and(Zero::is_zero) {
        return Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned());
    }

    let expression = Expr::apply("erf", [argument.clone()]);
    if argument.as_rational().is_some() {
        expression
    } else {
        expression.with_domain_condition(DomainCondition::predicate(
            REAL_ERF_DOMAIN_PREDICATE,
            [argument],
        ))
    }
}

#[cfg(test)]
mod tests {
    use crate::{DomainCondition, Expr, ExprView, Symbol, differentiate};

    use super::{REAL_ERF_DOMAIN_PREDICATE, erf};

    #[test]
    fn erf_zero_is_exact_and_preserves_source_conditions() {
        let condition = DomainCondition::predicate("test::condition", [Expr::symbol("x")]);
        let zero = Expr::integer(0).with_domain_condition(condition.clone());
        let value = erf(zero);
        assert_eq!(
            value,
            Expr::integer(0).with_domain_condition(condition.clone())
        );
        assert!(value.domain_conditions().contains(&condition));
    }

    #[test]
    fn symbolic_erf_is_guarded_and_not_speculatively_rewritten() {
        let x = Expr::symbol("x");
        let value = erf(x.clone());
        match value.view() {
            ExprView::Function { function, args } => {
                assert_eq!(function.name(), "erf");
                assert_eq!(args.len(), 1);
                assert_eq!(args.first(), Some(&x));
            }
            _ => panic!("expected symbolic erf application"),
        }
        assert!(value.domain_conditions().iter().any(|condition| matches!(
            condition,
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_ERF_DOMAIN_PREDICATE && args.as_ref() == [x.clone()]
        )));

        let negative = Expr::mul([Expr::integer(-1), x.clone()]);
        assert_eq!(
            erf(negative.clone()),
            Expr::apply("erf", [negative.clone()]).with_domain_condition(
                DomainCondition::predicate(REAL_ERF_DOMAIN_PREDICATE, [negative])
            )
        );
    }

    #[test]
    fn differentiation_uses_the_exact_erf_normalization_and_domain() {
        let x = Symbol::new("x");
        let value = erf(Expr::symbol("x"));
        let derivative = differentiate(&value, &x).expect("exact erf derivative");
        let rendered = derivative.to_string();
        assert!(rendered.contains("Pi^(1/2)") || rendered.contains("Pi^1/2"));
        assert!(rendered.contains("exp(-x^2)"));
        assert!(derivative.domain_conditions().iter().any(|condition| matches!(
            condition,
            DomainCondition::Predicate { name, .. } if name.as_ref() == REAL_ERF_DOMAIN_PREDICATE
        )));
    }
}
