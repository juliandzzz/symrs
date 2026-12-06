use symrs::math::{DifferentiationError, differentiate};
use symrs_core::{DomainCondition, Expr, ExprView, RewriteRule, Symbol, rewrite_bottom_up};

const HEAD: &str = "Derivative";
const MAX_VISITS: usize = 1_024;
const MAX_DEPTH: usize = 64;

pub(super) fn with_witness(integrand: &Expr, primitive: &Expr, variable: &Symbol) -> Option<Expr> {
    let function = match differentiate(primitive, variable) {
        Ok(value) => return Some(value),
        Err(DifferentiationError::UnsupportedFunction { function }) => function,
        Err(_) => return None,
    };

    let mut arguments = Vec::new();
    let mut visits = MAX_VISITS;
    let one = Expr::integer(1);
    let designator = Expr::symbol(&function);
    visit_bounded(integrand, 0, &mut visits, true, &mut |node| {
        if let ExprView::Function {
            function: head,
            args: [order, target, argument],
        } = node.view()
            && head.name() == HEAD
            && *order == one
            && *target == designator
        {
            arguments.push(argument);
        }
    })?;
    if arguments.is_empty() {
        return None;
    }

    // Known heads can also report UnsupportedFunction for particular arguments.
    let generic = Expr::apply(&function, [Expr::symbol(variable.name())]);
    if !matches!(
        differentiate(&generic, variable),
        Err(DifferentiationError::UnsupportedFunction { function: name }) if name == function
    ) {
        return None;
    }

    visit_bounded(primitive, 0, &mut visits, true, &mut |_| {})?;
    let lifted = rewrite_bottom_up(
        primitive,
        &Lift {
            function: &function,
            arguments,
        },
    )
    .ok()?;
    if lifted == *primitive {
        return None;
    }
    differentiate(&lifted, variable).ok()
}

struct Lift<'a> {
    function: &'a str,
    arguments: Vec<&'a Expr>,
}

impl RewriteRule for Lift<'_> {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Function {
            function,
            args: [argument],
        } = expression.view()
        else {
            return None;
        };
        (function.name() == self.function && self.arguments.contains(&argument)).then(|| {
            // The public Rubi constructor reduces order zero back to the original call.
            Expr::apply(
                HEAD,
                [
                    Expr::integer(0),
                    Expr::symbol(self.function),
                    argument.clone(),
                ],
            )
        })
    }
}

fn visit_bounded<'a>(
    expression: &'a Expr,
    depth: usize,
    visits: &mut usize,
    is_value: bool,
    visit_value: &mut impl FnMut(&'a Expr),
) -> Option<()> {
    if depth > MAX_DEPTH {
        return None;
    }
    *visits = visits.checked_sub(1)?;
    if is_value {
        visit_value(expression);
    }
    for child in expression.children() {
        visit_bounded(child, depth + 1, visits, is_value, visit_value)?;
    }
    for condition in expression.domain_conditions() {
        *visits = visits.checked_sub(1)?;
        let operands: &[Expr] = match condition {
            DomainCondition::NonZero(operand) => std::slice::from_ref(operand),
            DomainCondition::Predicate { args, .. } => args,
        };
        for operand in operands {
            visit_bounded(operand, depth + 1, visits, false, visit_value)?;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivative_witnesses_are_value_nodes_and_guard_operands_remain_unchanged() {
        let variable = Symbol::new("x");
        let x = Expr::symbol(variable.name());
        let f = Expr::symbol("opaque");
        let witness = Expr::apply(HEAD, [Expr::integer(1), f, x.clone()]);
        let value = Expr::apply("opaque", [x]);
        let guard = DomainCondition::predicate("sealed", [value.clone()]);
        let primitive = value.with_domain_condition(guard.clone());

        assert_eq!(
            with_witness(&witness, &primitive, &variable),
            Some(witness.with_domain_condition(guard))
        );
        let guard_only = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(witness));
        assert_eq!(with_witness(&guard_only, &primitive, &variable), None);
    }

    #[test]
    fn a_known_function_at_a_pole_is_not_reinterpreted_as_opaque() {
        let variable = Symbol::new("x");
        let zero = Expr::integer(0);
        let gamma_at_pole = Expr::apply("gamma", [zero.clone()]);
        let witness = Expr::apply(HEAD, [Expr::integer(1), Expr::symbol("gamma"), zero]);
        assert!(matches!(
            differentiate(&gamma_at_pole, &variable),
            Err(DifferentiationError::UnsupportedFunction { .. })
        ));
        assert_eq!(with_witness(&witness, &gamma_at_pole, &variable), None);
    }

    #[test]
    fn the_retry_does_not_lift_nonunary_calls_or_exceed_the_visit_budget() {
        let variable = Symbol::new("x");
        let x = Expr::symbol(variable.name());
        let witness = Expr::apply(HEAD, [Expr::integer(1), Expr::symbol("opaque"), x.clone()]);
        let nonunary = Expr::apply("opaque", [x.clone(), x.clone()]);
        assert_eq!(with_witness(&witness, &nonunary, &variable), None);

        let guarded = Expr::apply("opaque", [x.clone()])
            .with_domain_condition(DomainCondition::predicate("sealed", vec![x; MAX_VISITS]));
        assert_eq!(with_witness(&witness, &guarded, &variable), None);
    }
}
