//! Bottom-up expression rewriting and bounded fixed-point simplification.

use crate::expr::{Expr, ExprError, ExprView};
use std::{borrow::Cow, collections::HashMap};

/// A caller-supplied local rewrite. Soundness and side conditions belong to the
/// rule author. The domain-preserving driver retains source guards;
/// [`AlgebraicRewrite`] explicitly discards them.
pub trait RewriteRule: Send + Sync {
    /// Returns a replacement when this rule applies at the current node.
    fn apply(&self, expression: &Expr) -> Option<Expr>;
}

/// Result of an explicit bounded simplify-to-fixpoint operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimplifyResult {
    /// The last expression produced.
    pub expression: Expr,
    /// Number of bottom-up rewrite passes performed.
    pub passes: usize,
    /// Whether a pass reached a fixed point before the limit.
    pub converged: bool,
}

/// Explicit algebraic rewriting without domain conditions. Rules receive
/// value-only expressions, and all their replacements are stripped. The
/// caller is responsible for any domain assumptions the rules require.
#[derive(Clone, Copy, Debug, Default)]
pub struct AlgebraicRewrite;

impl AlgebraicRewrite {
    /// Applies a rule bottom-up, discarding domain conditions throughout.
    ///
    /// # Errors
    /// Returns an expression error if rebuilding makes a power undefined.
    pub fn rewrite(&self, expression: &Expr, rule: &dyn RewriteRule) -> Result<Expr, ExprError> {
        Ok(rewrite_with_rules(expression, &[rule], RewriteMode::Algebraic)?.into_owned())
    }

    /// Applies ordered rules bottom-up until stable or `max_passes` is reached.
    ///
    /// # Errors
    /// Returns an expression error if rebuilding makes a power undefined.
    pub fn simplify(
        &self,
        expression: &Expr,
        rules: &[&dyn RewriteRule],
        max_passes: usize,
    ) -> Result<SimplifyResult, ExprError> {
        simplify_with_mode(expression, rules, max_passes, RewriteMode::Algebraic)
    }
}

/// Rewrites every node bottom-up using one caller-provided rule.
///
/// # Errors
/// Returns an expression error if rebuilding makes a power undefined.
pub fn rewrite_bottom_up(expression: &Expr, rule: &dyn RewriteRule) -> Result<Expr, ExprError> {
    Ok(rewrite_with_rules(expression, &[rule], RewriteMode::Guarded)?.into_owned())
}

/// Iterates bottom-up rewriting over `rules` until a fixed point or `max_passes`.
///
/// # Errors
/// Propagates expression errors from rebuilding power nodes.
pub fn simplify(
    expression: &Expr,
    rules: &[&dyn RewriteRule],
    max_passes: usize,
) -> Result<SimplifyResult, ExprError> {
    simplify_with_mode(expression, rules, max_passes, RewriteMode::Guarded)
}

#[derive(Clone, Copy)]
enum RewriteMode {
    Guarded,
    Algebraic,
}

fn simplify_with_mode(
    expression: &Expr,
    rules: &[&dyn RewriteRule],
    max_passes: usize,
    mode: RewriteMode,
) -> Result<SimplifyResult, ExprError> {
    let mut current = match mode {
        RewriteMode::Guarded => expression.clone(),
        RewriteMode::Algebraic => expression.strip_conditions_for_algebraic(),
    };
    for pass in 1..=max_passes {
        match rewrite_with_rules(&current, rules, mode)? {
            Cow::Borrowed(_) => {
                return Ok(SimplifyResult {
                    expression: current,
                    passes: pass,
                    converged: true,
                });
            }
            Cow::Owned(next) if next == current => {
                return Ok(SimplifyResult {
                    expression: next,
                    passes: pass,
                    converged: true,
                });
            }
            Cow::Owned(next) => current = next,
        }
    }
    Ok(SimplifyResult {
        expression: current,
        passes: max_passes,
        converged: false,
    })
}

fn rewrite_with_rules<'a>(
    expression: &'a Expr,
    rules: &[&dyn RewriteRule],
    mode: RewriteMode,
) -> Result<Cow<'a, Expr>, ExprError> {
    rewrite_node(expression, rules, mode, &mut HashMap::new())
}

fn rewrite_node<'a>(
    expression: &'a Expr,
    rules: &[&dyn RewriteRule],
    mode: RewriteMode,
    memo: &mut HashMap<usize, Cow<'a, Expr>>,
) -> Result<Cow<'a, Expr>, ExprError> {
    let id = expression.value_node_id();
    if let Some(result) = memo.get(&id) {
        return Ok(result.clone());
    }
    let rebuilt = match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => Cow::Borrowed(expression),
        ExprView::Add(terms) => match rewrite_slice(terms, rules, mode, memo)? {
            Some(new_terms) => Cow::Owned(Expr::add(new_terms)),
            None => Cow::Borrowed(expression),
        },
        ExprView::Mul(factors) => match rewrite_slice(factors, rules, mode, memo)? {
            Some(new_factors) => Cow::Owned(Expr::mul(new_factors)),
            None => Cow::Borrowed(expression),
        },
        ExprView::Pow { base, exponent } => match rewrite_node(base, rules, mode, memo)? {
            Cow::Owned(new_base) => Cow::Owned(Expr::pow(new_base, exponent.clone())?),
            Cow::Borrowed(_) => Cow::Borrowed(expression),
        },
        ExprView::RationalPow { base, exponent } => match rewrite_node(base, rules, mode, memo)? {
            Cow::Owned(new_base) => Cow::Owned(Expr::pow_rational(new_base, exponent.clone())?),
            Cow::Borrowed(_) => Cow::Borrowed(expression),
        },
        ExprView::Function { function, args } => match rewrite_slice(args, rules, mode, memo)? {
            Some(new_args) => Cow::Owned(Expr::apply(function.name(), new_args)),
            None => Cow::Borrowed(expression),
        },
    };

    let mut current = match (mode, rebuilt) {
        (RewriteMode::Guarded, Cow::Borrowed(_)) => Cow::Borrowed(expression),
        (RewriteMode::Guarded, Cow::Owned(node)) => {
            if expression.domain_conditions().is_empty() {
                Cow::Owned(node)
            } else {
                Cow::Owned(node.with_conditions(expression.domain_conditions().iter().cloned()))
            }
        }
        (RewriteMode::Algebraic, Cow::Borrowed(_)) => {
            if expression.domain_conditions().is_empty() {
                Cow::Borrowed(expression)
            } else {
                Cow::Owned(expression.strip_conditions_for_algebraic())
            }
        }
        (RewriteMode::Algebraic, Cow::Owned(node)) => {
            Cow::Owned(node.strip_conditions_for_algebraic())
        }
    };
    let rebuilt_conditions = match (&current, mode) {
        (Cow::Owned(node), RewriteMode::Guarded) if !node.domain_conditions().is_empty() => {
            Some(node.domain_conditions().to_vec())
        }
        _ => None,
    };
    for rule in rules {
        if let Some(replacement) = rule.apply(current.as_ref()) {
            current = Cow::Owned(match mode {
                RewriteMode::Guarded => {
                    let with_expr = if expression.domain_conditions().is_empty() {
                        replacement
                    } else {
                        replacement.with_conditions(expression.domain_conditions().iter().cloned())
                    };
                    match &rebuilt_conditions {
                        Some(conds) => with_expr.with_conditions(conds.iter().cloned()),
                        None => with_expr,
                    }
                }
                RewriteMode::Algebraic => replacement.strip_conditions_for_algebraic(),
            });
        }
    }
    memo.insert(id, current.clone());
    Ok(current)
}

fn rewrite_slice<'a>(
    items: &'a [Expr],
    rules: &[&dyn RewriteRule],
    mode: RewriteMode,
    memo: &mut HashMap<usize, Cow<'a, Expr>>,
) -> Result<Option<Vec<Expr>>, ExprError> {
    let mut rebuilt: Option<Vec<Expr>> = None;
    for (index, item) in items.iter().enumerate() {
        let next = rewrite_node(item, rules, mode, memo)?;
        if let Some(out) = rebuilt.as_mut() {
            out.push(next.into_owned());
        } else if let Cow::Owned(owned) = next {
            let mut out = Vec::with_capacity(items.len());
            out.extend(items[..index].iter().cloned());
            out.push(owned);
            rebuilt = Some(out);
        }
    }
    Ok(rebuilt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DomainCondition;

    struct UserDefinedAtZero;

    impl RewriteRule for UserDefinedAtZero {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            match expression.view() {
                ExprView::Function { function, args }
                    if function.name() == "f" && args == [Expr::integer(0)] =>
                {
                    Some(Expr::integer(7))
                }
                _ => None,
            }
        }
    }

    #[test]
    fn explicit_rewriting_preserves_domain_guards_and_reaches_a_fixed_point() {
        let rule = UserDefinedAtZero;
        let x = Expr::symbol("x");
        let guarded = Expr::apply("f", [Expr::integer(0)])
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        let once =
            rewrite_bottom_up(&guarded, &rule).expect("rule does not create undefined powers");
        assert_eq!(
            once.as_rational(),
            Some(&num_rational::BigRational::from_integer(7.into()))
        );
        assert_eq!(once.domain_conditions(), &[DomainCondition::NonZero(x)]);

        let result = simplify(&guarded, &[&rule], 4).expect("bounded rewrite");
        assert_eq!(result.expression, once);
        assert!(result.converged);
        assert!(result.passes <= 2);
    }

    #[test]
    fn an_unmatched_rule_leaves_the_expression_unchanged() {
        let expression = Expr::apply("g", [Expr::symbol("x")]);
        let result = simplify(&expression, &[&UserDefinedAtZero], 3).expect("no-op rewrite");
        assert_eq!(result.expression, expression);
        assert!(result.converged);
    }

    #[test]
    fn bottom_up_rewriting_preserves_native_rational_powers_and_guards() {
        let x = Expr::symbol("x");
        let source = Expr::pow_rational(x, num_rational::BigRational::new(1.into(), 2.into()))
            .expect("real square root");
        let rebuilt = rewrite_bottom_up(&source, &UserDefinedAtZero)
            .expect("unmatched rewrite preserves exact power");
        assert_eq!(rebuilt, source);
        assert_eq!(rebuilt.domain_conditions(), source.domain_conditions());
    }

    struct ConditionFreeMarker;

    impl RewriteRule for ConditionFreeMarker {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            expression
                .domain_conditions()
                .is_empty()
                .then(|| Expr::integer(7))
        }
    }

    #[test]
    fn algebraic_rewrite_discards_input_conditions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let guarded = x.with_domain_condition(DomainCondition::NonZero(y));

        let algebraic = AlgebraicRewrite
            .rewrite(&guarded, &ConditionFreeMarker)
            .expect("the rule produces a defined value");
        assert_eq!(algebraic, Expr::integer(7));
        assert!(algebraic.domain_conditions().is_empty());

        let certified = rewrite_bottom_up(&guarded, &ConditionFreeMarker)
            .expect("unmatched rewrite preserves the guarded expression");
        assert_eq!(certified, guarded);
    }

    struct GuardedReplacement;

    impl RewriteRule for GuardedReplacement {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            matches!(expression.view(), ExprView::Symbol(symbol) if symbol.name() == "x").then(
                || {
                    Expr::symbol("y")
                        .with_domain_condition(DomainCondition::NonZero(Expr::symbol("z")))
                },
            )
        }
    }

    #[test]
    fn algebraic_rewrite_strips_replacement_conditions() {
        let rewritten = AlgebraicRewrite
            .rewrite(&Expr::symbol("x"), &GuardedReplacement)
            .expect("the replacement is algebraically defined");
        assert_eq!(rewritten, Expr::symbol("y"));
        assert!(rewritten.domain_conditions().is_empty());
    }

    struct RemoveWrapper;

    impl RewriteRule for RemoveWrapper {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            match expression.view() {
                ExprView::Function { function, args } if function.name() == "wrapper" => {
                    Some(args[0].clone())
                }
                _ => None,
            }
        }
    }

    fn assert_condition_free(expression: &Expr) {
        expression.visit_unique(|node| {
            assert!(
                node.domain_conditions().is_empty(),
                "guarded node survived algebraic rewrite: {node:?}"
            );
        });
    }

    struct NoRewrite;

    impl RewriteRule for NoRewrite {
        fn apply(&self, _expression: &Expr) -> Option<Expr> {
            None
        }
    }

    struct ProductReplacement {
        product: Expr,
    }

    impl RewriteRule for ProductReplacement {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            matches!(expression.view(), ExprView::Symbol(symbol) if symbol.name() == "z")
                .then(|| self.product.clone())
        }
    }

    #[test]
    fn algebraic_rewrite_strips_nested_product_conditions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let inverse = Expr::pow(x.clone(), -1).expect("the symbolic inverse is guarded");
        let guarded_product = Expr::mul([inverse, y]);
        assert!(!guarded_product.domain_conditions().is_empty());

        let untouched = AlgebraicRewrite
            .rewrite(&guarded_product, &NoRewrite)
            .expect("rebuilding the product is defined");
        assert_condition_free(&untouched);

        let replacement = AlgebraicRewrite
            .rewrite(
                &Expr::symbol("z"),
                &ProductReplacement {
                    product: guarded_product,
                },
            )
            .expect("the replacement product is defined");
        assert_condition_free(&replacement);
    }

    #[test]
    fn certified_rewriting_preserves_nested_product_guards() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let inverse = Expr::pow(x, -1).expect("the symbolic inverse is guarded");
        let guarded_product = Expr::mul([inverse, y]);

        let certified = rewrite_bottom_up(&guarded_product, &NoRewrite)
            .expect("unmatched rewriting preserves the guarded product");
        assert_eq!(certified, guarded_product);
        assert!(!certified.domain_conditions().is_empty());
    }

    #[test]
    fn algebraic_simplify_converges_without_guards() {
        let x = Expr::symbol("x");
        let source = Expr::apply("wrapper", [x.clone()])
            .with_domain_condition(DomainCondition::NonZero(Expr::symbol("y")));

        let outcome = AlgebraicRewrite
            .simplify(&source, &[&RemoveWrapper], 4)
            .expect("bounded algebraic rewriting");
        assert_eq!(outcome.expression, x);
        assert!(outcome.converged);
        assert!(outcome.expression.domain_conditions().is_empty());
    }
}
