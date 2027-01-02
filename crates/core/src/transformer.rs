//! Composable, reusable expression transformers.
//!
//! A [`Transformer`] is an immutable pipeline of whole-expression steps. Steps are
//! built with module-style constructors (`Transformer::expand`,
//! `Transformer::replace`, ...) and composed with [`Transformer::seq`] or
//! [`Transformer::then`]. Execution borrows a [`SymbolRegistry`] so that pattern
//! matching, replacement, and attribute canonicalization all consult the same
//! symbol declarations.
//!
//! Control flow is deliberately explicit: [`Transformer::break_chain`] stops the
//! current chain and any enclosing `if_then`/`if_changed` body. `repeat` and
//! `map_terms` are chain boundaries that absorb the signal once their own work is
//! complete.

use std::collections::HashMap;
use std::sync::Arc;

use num_traits::ToPrimitive;
use rayon::prelude::*;

use crate::attributes::{SymbolRegistry, canonicalize_attributes};
use crate::pattern::{MatchOptions, Pattern, PatternCondition, contains_value, has_match};
use crate::replacement::{
    Replacement, RewriteError, RewriteRuleSpec, replace_all, replace_multiple,
};
use crate::{ActiveCancellation, Expr, ExprError, ExprView, check_cancelled};

/// An immutable, reusable expression transformation pipeline.
///
/// Building a transformer does not execute anything. Call [`Transformer::apply`]
/// with an expression and a symbol registry to run the pipeline.
#[derive(Clone)]
pub struct Transformer {
    steps: Steps,
}

impl Default for Transformer {
    fn default() -> Self {
        Self {
            steps: Arc::from(Vec::<Step>::new()),
        }
    }
}

impl Transformer {
    /// Creates an empty transformer that returns its input unchanged.
    pub fn new() -> Self {
        Self::default()
    }

    /// Expands products over sums and distributes positive integer powers over
    /// sums and products. Domain conditions attached to rebuilt nodes are preserved.
    pub fn expand() -> Self {
        Self::single(Step::Expand)
    }

    /// Replaces every non-overlapping occurrence matching `pattern`.
    ///
    /// `condition` is evaluated after a structural match; `options` controls
    /// the visited levels and sequence-capture greediness.
    pub fn replace(
        pattern: Pattern,
        rhs: impl Into<Replacement>,
        condition: impl Into<Option<PatternCondition>>,
        options: MatchOptions,
    ) -> Self {
        let rule = RewriteRuleSpec::new(pattern, rhs);
        let rule = match condition.into() {
            Some(condition) => rule.with_condition(condition),
            None => rule,
        };
        Self::single(Step::Replace {
            rule: Arc::new(rule),
            options,
        })
    }

    /// Applies the first applicable rule from `rules` at every visited site.
    pub fn replace_multiple(
        rules: impl IntoIterator<Item = RewriteRuleSpec>,
        options: MatchOptions,
    ) -> Self {
        Self::single(Step::ReplaceMultiple {
            rules: Arc::from(rules.into_iter().collect::<Vec<_>>()),
            options,
        })
    }

    /// Canonicalizes expressions using a fixed snapshot of `registry`.
    ///
    /// The snapshot makes the step independent of the registry passed to
    /// [`Transformer::apply`], which is useful for reusable pipelines.
    pub fn canonicalize_attributes(registry: impl Into<Arc<SymbolRegistry>>) -> Self {
        Self::single(Step::CanonicalizeAttributes {
            registry: registry.into(),
        })
    }

    /// Runs transformers in order.
    pub fn seq(transformers: impl IntoIterator<Item = Transformer>) -> Self {
        let mut steps = Vec::new();
        for transformer in transformers {
            steps.extend(transformer.steps.iter().cloned());
        }
        Self {
            steps: Arc::from(steps),
        }
    }

    /// Appends another transformer to this pipeline.
    #[must_use]
    pub fn then(self, next: Transformer) -> Self {
        Self::seq([self, next])
    }

    /// Repeats `body` until it leaves the expression unchanged, for at most
    /// `max_iters` iterations. A `break_chain` inside `body` also stops the loop.
    pub fn repeat(body: Transformer, max_iters: usize) -> Self {
        Self::single(Step::Repeat {
            body: body.steps,
            max_iters,
        })
    }

    /// Applies `body` to every term of a sum. Non-sum expressions are treated as
    /// a single term. Terms keep their input order and results are deterministic.
    pub fn map_terms(body: Transformer) -> Self {
        Self::map_terms_with_threshold(body, MAP_TERMS_PARALLEL_THRESHOLD)
    }

    /// Like [`Transformer::map_terms`], with an explicit Rayon threshold.
    pub fn map_terms_with_threshold(body: Transformer, parallel_threshold: usize) -> Self {
        Self::single(Step::MapTerms {
            body: body.steps,
            parallel_threshold,
        })
    }

    /// Applies `body` when `predicate` holds for the current expression.
    pub fn if_then(predicate: Predicate, body: Transformer) -> Self {
        Self::single(Step::IfThen {
            predicate,
            body: body.steps,
        })
    }

    /// Runs `step`; when it changes the expression, runs `on_changed` on the
    /// result.
    pub fn if_changed(step: Transformer, on_changed: Transformer) -> Self {
        Self::single(Step::IfChanged {
            step: step.steps,
            on_changed: on_changed.steps,
        })
    }

    /// Stops the current chain, including enclosing conditional bodies.
    pub fn break_chain() -> Self {
        Self::single(Step::BreakChain)
    }

    /// Defers a transformer to a replacement binding.
    ///
    /// The returned builder produces a [`Replacement`] that applies the inner
    /// transformer to the named capture only after wildcard substitution. The
    /// capture is not re-matched by the replacement that produced it.
    pub fn hold(inner: Transformer) -> HeldTransformer {
        HeldTransformer { inner }
    }

    /// Executes the pipeline against `expression`.
    ///
    /// # Errors
    /// Returns cancellation or the matching, replacement, or expression error raised by the first
    /// failing step.
    pub fn apply(
        &self,
        expression: &Expr,
        registry: &SymbolRegistry,
    ) -> Result<Expr, RewriteError> {
        Ok(run_steps(&self.steps, expression, registry)?.expression)
    }

    fn single(step: Step) -> Self {
        Self {
            steps: Arc::from(vec![step]),
        }
    }
}

/// Builder returned by [`Transformer::hold`].
#[derive(Clone)]
pub struct HeldTransformer {
    inner: Transformer,
}

impl HeldTransformer {
    /// Applies the held transformer to a capture during replacement.
    #[must_use]
    pub fn on_binding(self, name: impl Into<String>) -> Replacement {
        let inner = self.inner;
        Replacement::binding_transform(name, move |value, registry| inner.apply(value, registry))
    }
}

/// A condition used by [`Transformer::if_then`].
#[derive(Clone)]
pub enum Predicate {
    /// True when the exact value occurs anywhere in the expression tree.
    Contains(Expr),
    /// True when the pattern has at least one match.
    Matches {
        /// The pattern to search for.
        pattern: Pattern,
        /// An optional condition on the complete match.
        condition: Option<PatternCondition>,
        /// The traversal and search policy.
        options: MatchOptions,
    },
    /// Caller-defined predicate.
    Custom(CustomPredicate),
}

impl Predicate {
    /// Creates an exact-value containment predicate.
    pub fn contains(value: Expr) -> Self {
        Self::Contains(value)
    }

    /// Creates a pattern predicate with default [`MatchOptions`].
    pub fn matches(pattern: Pattern) -> Self {
        Self::matches_with(pattern, None, MatchOptions::default())
    }

    /// Creates a pattern predicate with an optional condition and explicit
    /// traversal options.
    pub fn matches_with(
        pattern: Pattern,
        condition: impl Into<Option<PatternCondition>>,
        options: MatchOptions,
    ) -> Self {
        let condition = condition.into();
        Self::Matches {
            pattern,
            condition,
            options,
        }
    }

    /// Creates a caller-defined predicate.
    pub fn custom(
        predicate: impl Fn(&Expr) -> Result<bool, RewriteError> + Send + Sync + 'static,
    ) -> Self {
        Self::Custom(Arc::new(predicate))
    }

    fn test(&self, expression: &Expr, registry: &SymbolRegistry) -> Result<bool, RewriteError> {
        match self {
            Self::Contains(value) => Ok(contains_value(expression, value)),
            Self::Matches {
                pattern,
                condition,
                options,
            } => Ok(has_match(
                pattern,
                expression,
                registry,
                options,
                condition.as_ref(),
            )?),
            Self::Custom(predicate) => predicate(expression),
        }
    }
}

/// Expands products over sums and distributes positive integer powers over
/// sums and products, preserving domain conditions.
pub fn expand(expression: &Expr) -> Result<Expr, ExprError> {
    let mut memo = HashMap::new();
    expand_with_memo(expression, &mut memo)
}

/// Number of summands at which [`Transformer::map_terms`] switches to Rayon.
const MAP_TERMS_PARALLEL_THRESHOLD: usize = 32;

type Steps = Arc<[Step]>;

/// A user predicate used by [`Transformer::if_then`].
type CustomPredicate = Arc<dyn Fn(&Expr) -> Result<bool, RewriteError> + Send + Sync>;

#[derive(Clone)]
enum Step {
    Expand,
    Replace {
        rule: Arc<RewriteRuleSpec>,
        options: MatchOptions,
    },
    ReplaceMultiple {
        rules: Arc<[RewriteRuleSpec]>,
        options: MatchOptions,
    },
    CanonicalizeAttributes {
        registry: Arc<SymbolRegistry>,
    },
    Repeat {
        body: Steps,
        max_iters: usize,
    },
    MapTerms {
        body: Steps,
        parallel_threshold: usize,
    },
    IfThen {
        predicate: Predicate,
        body: Steps,
    },
    IfChanged {
        step: Steps,
        on_changed: Steps,
    },
    BreakChain,
}

struct Outcome {
    expression: Expr,
    broke: bool,
}

impl Outcome {
    fn complete(expression: Expr) -> Self {
        Self {
            expression,
            broke: false,
        }
    }

    fn broken(expression: Expr) -> Self {
        Self {
            expression,
            broke: true,
        }
    }
}

fn run_steps(
    steps: &[Step],
    expression: &Expr,
    registry: &SymbolRegistry,
) -> Result<Outcome, RewriteError> {
    let mut current = expression.clone();
    for step in steps {
        check_cancelled()?;
        let outcome = run_step(step, &current, registry)?;
        current = outcome.expression;
        if outcome.broke {
            return Ok(Outcome::broken(current));
        }
    }
    Ok(Outcome::complete(current))
}

fn run_step(
    step: &Step,
    expression: &Expr,
    registry: &SymbolRegistry,
) -> Result<Outcome, RewriteError> {
    match step {
        Step::Expand => Ok(Outcome::complete(expand(expression)?)),
        Step::Replace { rule, options } => Ok(Outcome::complete(replace_all(
            expression, rule, registry, options,
        )?)),
        Step::ReplaceMultiple { rules, options } => Ok(Outcome::complete(replace_multiple(
            expression, rules, registry, options,
        )?)),
        Step::CanonicalizeAttributes { registry: snapshot } => Ok(Outcome::complete(
            canonicalize_attributes(expression, snapshot)?,
        )),
        Step::Repeat { body, max_iters } => Ok(Outcome::complete(run_repeat(
            body, *max_iters, expression, registry,
        )?)),
        Step::MapTerms {
            body,
            parallel_threshold,
        } => Ok(Outcome::complete(run_map_terms(
            body,
            *parallel_threshold,
            expression,
            registry,
        )?)),
        Step::IfThen { predicate, body } => {
            if predicate.test(expression, registry)? {
                run_steps(body, expression, registry)
            } else {
                Ok(Outcome::complete(expression.clone()))
            }
        }
        Step::IfChanged { step, on_changed } => {
            let outcome = run_steps(step, expression, registry)?;
            if outcome.broke || outcome.expression == *expression {
                Ok(outcome)
            } else {
                run_steps(on_changed, &outcome.expression, registry)
            }
        }
        Step::BreakChain => Ok(Outcome::broken(expression.clone())),
    }
}

fn run_repeat(
    body: &[Step],
    max_iters: usize,
    expression: &Expr,
    registry: &SymbolRegistry,
) -> Result<Expr, RewriteError> {
    let mut current = expression.clone();
    for _ in 0..max_iters {
        check_cancelled()?;
        let outcome = run_steps(body, &current, registry)?;
        let changed = outcome.expression != current;
        current = outcome.expression;
        if !changed || outcome.broke {
            break;
        }
    }
    Ok(current)
}

fn run_map_terms(
    body: &[Step],
    parallel_threshold: usize,
    expression: &Expr,
    registry: &SymbolRegistry,
) -> Result<Expr, RewriteError> {
    let ExprView::Add(terms) = expression.view() else {
        return Ok(run_steps(body, expression, registry)?.expression);
    };
    let map_term = |term: &Expr| {
        check_cancelled()?;
        run_steps(body, term, registry).map(|outcome| outcome.expression)
    };
    let mapped = if terms.len() >= parallel_threshold {
        let active = ActiveCancellation::snapshot();
        let results = terms
            .par_iter()
            .map(|term| active.enter(|| map_term(term)))
            .collect::<Vec<_>>();
        results.into_iter().collect::<Result<Vec<_>, _>>()?
    } else {
        terms.iter().map(map_term).collect::<Result<Vec<_>, _>>()?
    };
    Ok(Expr::add(mapped).with_conditions(expression.domain_conditions().iter().cloned()))
}

fn expand_with_memo(expression: &Expr, memo: &mut HashMap<Expr, Expr>) -> Result<Expr, ExprError> {
    check_cancelled().map_err(ExprError::Cancelled)?;
    if let Some(expanded) = memo.get(expression) {
        return Ok(expanded.clone());
    }
    let expanded = match expression.view() {
        ExprView::Rational(value) => Expr::from_normalized_rational(value.clone()),
        ExprView::Symbol(symbol) => Expr::symbol(symbol.name()),
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| expand_with_memo(term, memo))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Mul(factors) => {
            let factors = factors
                .iter()
                .map(|factor| expand_with_memo(factor, memo))
                .collect::<Result<Vec<_>, _>>()?;
            expand_product(factors)?
        }
        ExprView::Pow { base, exponent } => {
            let base = expand_with_memo(base, memo)?;
            match exponent.to_u32() {
                Some(power) if power > 1 => match base.view() {
                    ExprView::Add(_) => {
                        let mut product = base.clone();
                        for bit in (0..power.ilog2()).rev() {
                            product = multiply_expanded(&product, &product)?;
                            if power & (1 << bit) != 0 {
                                product = multiply_expanded(&product, &base)?;
                            }
                        }
                        product
                    }
                    ExprView::Mul(factors) => {
                        let mut product = Expr::integer(1);
                        for factor in factors {
                            check_cancelled().map_err(ExprError::Cancelled)?;
                            let powered = Expr::pow(factor.clone(), exponent.clone())?;
                            product = Expr::mul([product, powered]);
                        }
                        product
                    }
                    _ => Expr::pow(base, exponent.clone())?,
                },
                _ => Expr::pow(base, exponent.clone())?,
            }
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(expand_with_memo(base, memo)?, exponent.clone())?
        }
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter()
                .map(|argument| expand_with_memo(argument, memo))
                .collect::<Result<Vec<_>, _>>()?,
        ),
    };
    let expanded = expanded.with_conditions(expression.domain_conditions().iter().cloned());
    memo.insert(expression.clone(), expanded.clone());
    Ok(expanded)
}

fn expand_product(factors: Vec<Expr>) -> Result<Expr, ExprError> {
    factors
        .into_iter()
        .try_fold(Expr::integer(1), |product, factor| {
            multiply_expanded(&product, &factor)
        })
}

/// Multiplies two expanded operands, distributing a sum on either side and
/// normalizing immediately so duplicate terms collect after every step.
fn multiply_expanded(left: &Expr, right: &Expr) -> Result<Expr, ExprError> {
    check_cancelled().map_err(ExprError::Cancelled)?;
    let product = match (left.view(), right.view()) {
        (ExprView::Add(terms), _) => Expr::add(
            terms
                .iter()
                .map(|term| multiply_expanded(term, right))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        (_, ExprView::Add(terms)) => Expr::add(
            terms
                .iter()
                .map(|term| multiply_expanded(left, term))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        _ => Expr::mul([left.clone(), right.clone()]),
    };
    Ok(product.with_conditions(
        left.domain_conditions()
            .iter()
            .chain(right.domain_conditions())
            .cloned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DomainCondition;

    #[test]
    fn cancellation_stops_expansion_and_pipeline_steps() {
        let input = Expr::symbol("x");
        let registry = SymbolRegistry::default();
        let token = crate::CancellationToken::new();
        let cancel = token.clone();
        let stop = Predicate::custom(move |_| {
            cancel.cancel();
            Ok(false)
        });
        let pipeline =
            Transformer::if_then(stop, Transformer::new()).then(Transformer::break_chain());
        crate::with_cancellation(&token, || {
            let reason = crate::Cancelled::requested();
            assert_eq!(
                pipeline.apply(&input, &registry),
                Err(RewriteError::Cancelled(reason))
            );
            assert_eq!(expand(&input), Err(ExprError::Cancelled(reason)));
        });
    }

    #[test]
    fn parallel_map_inherits_the_callers_token() {
        let token = crate::CancellationToken::new();
        let input = Expr::add([Expr::symbol("x"), Expr::symbol("y")]);
        let cancel = Predicate::custom(|_| {
            crate::cancel::current_token().unwrap().cancel();
            check_cancelled()?;
            Ok(false)
        });
        let body = Transformer::if_then(cancel, Transformer::new());
        let map = Transformer::map_terms_with_threshold(body, 1);
        let result =
            crate::with_cancellation(&token, || map.apply(&input, &SymbolRegistry::default()));
        assert_eq!(
            result,
            Err(RewriteError::Cancelled(crate::Cancelled::requested()))
        );
        assert!(token.is_cancelled());
    }

    #[test]
    fn binary_expansion_handles_full_width_exponents_after_cancellation() {
        // sqrt(2) - 2/sqrt(2) stays a sum until distribution cancels its square.
        let half = num_rational::BigRational::new(1.into(), 2.into());
        let sum = Expr::add([
            Expr::pow_rational(Expr::integer(2), half.clone()).unwrap(),
            Expr::mul([
                Expr::integer(-2),
                Expr::pow_rational(Expr::integer(2), -half).unwrap(),
            ]),
        ]);
        assert!(matches!(sum.view(), ExprView::Add(_)));
        let guard = DomainCondition::NonZero(Expr::symbol("y"));
        let sum = sum.with_domain_condition(guard.clone());
        for n in [2, 1 << 16, u32::MAX] {
            let input = Expr::pow(sum.clone(), n).unwrap();
            let result = Transformer::expand()
                .apply(&input, &SymbolRegistry::default())
                .unwrap();
            assert_eq!(
                result,
                Expr::integer(0).with_domain_condition(guard.clone())
            );
        }
    }

    #[test]
    fn binary_expansion_collects_guarded_binomial_coefficients() {
        let x = Expr::symbol("x");
        let guard = DomainCondition::NonZero(Expr::symbol("y"));
        let sum = Expr::add([x.clone(), Expr::integer(1)]).with_domain_condition(guard.clone());
        for n in [16u32, 31, 64] {
            let input = Expr::pow(sum.clone(), n).unwrap();
            let result = Transformer::expand()
                .apply(&input, &SymbolRegistry::default())
                .unwrap();
            let mut coefficient = 1u128;
            let mut terms = vec![Expr::integer(1)];
            for k in 1..=n {
                coefficient = coefficient * u128::from(n + 1 - k) / u128::from(k);
                terms.push(Expr::mul([
                    Expr::integer(coefficient),
                    Expr::pow(x.clone(), k).unwrap(),
                ]));
            }
            assert_eq!(
                result,
                Expr::add(terms).with_domain_condition(guard.clone())
            );
        }
    }
}
