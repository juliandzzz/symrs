//! Bounded expression-pattern matching and guard-preserving rewriting.
//!
//! This Math-facing layer compiles Expr-shaped patterns to the existing Core
//! matcher, fixing Add/Mul heads as associative and commutative. It adds public
//! work/node/depth bounds, guard obligations, and a terminating rewrite driver.

#![allow(clippy::mutable_key_type)] // Expr equality/hash ignore its derived OnceLock cache.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};

use thiserror::Error;

use crate::expr::{DomainCondition, Expr, ExprError, ExprView, Symbol};
use crate::pattern::Pattern as CorePattern;

use matching::{compile_pattern, match_compiled, substitution_map};

mod matching;

/// A value expression plus the symbols that should act as pattern variables.
///
/// Symbols not listed as variables are literal pattern leaves. A variable is
/// captured as one existing expression operand; it does not capture an
/// arbitrary sequence of Add/Mul operands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExprPattern {
    expression: Expr,
    variables: BTreeSet<Symbol>,
}

impl ExprPattern {
    /// Creates a pattern with explicitly selected symbol variables.
    ///
    /// Every variable must occur in the value tree, not only in a guard.
    ///
    /// # Errors
    /// Returns an error when a declared variable does not occur in the value.
    pub fn new(
        expression: Expr,
        variables: impl IntoIterator<Item = Symbol>,
    ) -> Result<Self, ExprPatternError> {
        let variables = variables.into_iter().collect::<BTreeSet<_>>();
        let value_symbols = value_symbols(&expression);
        if let Some(variable) = variables
            .iter()
            .find(|variable| !value_symbols.contains(*variable))
        {
            return Err(ExprPatternError::VariableNotInValue {
                name: variable.name().to_owned(),
            });
        }
        Ok(Self {
            expression,
            variables,
        })
    }

    /// Returns the source pattern expression.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Returns the symbols treated as pattern variables.
    pub fn variables(&self) -> &BTreeSet<Symbol> {
        &self.variables
    }
}

/// An invalid declaration of Expr pattern variables.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExprPatternError {
    /// The variable is absent from the pattern's value tree.
    #[error("pattern variable {name} does not occur in the pattern value")]
    VariableNotInValue {
        /// The absent symbol name.
        name: String,
    },
}

/// Bounds one public pattern-matching attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExprMatchLimits {
    /// Maximum expression and guard nodes inspected, counting repeated DAG edges.
    pub max_nodes: usize,
    /// Maximum total work units, including Core matcher states.
    pub max_work: usize,
    /// Maximum nested value/guard depth; the root has depth one.
    pub max_depth: usize,
}

impl Default for ExprMatchLimits {
    fn default() -> Self {
        Self {
            max_nodes: 100_000,
            max_work: 20_000,
            max_depth: 256,
        }
    }
}

/// A resource bound used by matching or rewriting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RewriteResource {
    /// Expression or guard nodes inspected.
    Nodes,
    /// Matcher, traversal, and reconstruction work.
    Work,
    /// Recursive expression depth.
    Depth,
    /// Fixed-point passes.
    Passes,
}

/// A matching error other than an ordinary non-match.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExprMatchError {
    /// A node, work, or depth limit was exhausted.
    #[error("expression matching exceeded the {resource:?} limit ({limit})")]
    ResourceLimit {
        /// The exhausted bound.
        resource: RewriteResource,
        /// The configured maximum.
        limit: usize,
    },
    /// A matched domain-condition expression could not be substituted safely.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The internal matcher rejected an unsupported pattern form.
    #[error("unsupported internal pattern: {0}")]
    UnsupportedPattern(String),
}

/// Consistent symbol bindings produced by a successful match.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ExprBindings(BTreeMap<Symbol, Expr>);

impl ExprBindings {
    /// Returns a binding for the given pattern symbol, if present.
    pub fn get(&self, symbol: &Symbol) -> Option<&Expr> {
        self.0.get(symbol)
    }

    /// Iterates over bindings in deterministic symbol order.
    pub fn iter(&self) -> impl Iterator<Item = (&Symbol, &Expr)> {
        self.0.iter()
    }

    /// Returns the number of captured symbols.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns true when no symbols were captured.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A successful pattern match and its measured work.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExprMatchResult {
    /// Consistent values for the pattern variables.
    pub bindings: ExprBindings,
    /// Work units consumed by this attempt.
    pub work: usize,
    /// Expression/guard nodes inspected by this attempt.
    pub nodes: usize,
}

pub use matching::match_expr;

/// A caller-authored rewrite rule over the Expr pattern subset.
///
/// Rule soundness and extra mathematical premises remain the rule author's
/// responsibility; the engine checks matching, substitution, and guard retention.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PatternRewriteRule {
    pattern: ExprPattern,
    replacement: Expr,
}

impl PatternRewriteRule {
    /// Creates a rewrite rule from an explicit pattern and replacement.
    pub fn new(pattern: ExprPattern, replacement: Expr) -> Self {
        Self {
            pattern,
            replacement,
        }
    }

    /// Returns the left-hand-side pattern.
    pub fn pattern(&self) -> &ExprPattern {
        &self.pattern
    }

    /// Returns the right-hand-side expression template.
    pub fn replacement(&self) -> &Expr {
        &self.replacement
    }
}

/// Bounds a single rewrite pass or fixed-point rewrite operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RewriteLimits {
    /// Maximum expression and guard nodes inspected across the operation.
    pub max_nodes: usize,
    /// Maximum total work units across traversal and matcher states.
    pub max_work: usize,
    /// Maximum nested value/guard depth; the root has depth one.
    pub max_depth: usize,
    /// Maximum completed passes in fixed-point mode.
    pub max_passes: usize,
}

impl Default for RewriteLimits {
    fn default() -> Self {
        Self {
            max_nodes: 100_000,
            max_work: 200_000,
            max_depth: 256,
            max_passes: 64,
        }
    }
}

/// A rewrite-engine error for one-pass processing.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RewriteError {
    /// A node, work, or depth limit was exhausted.
    #[error("bounded rewriting exceeded the {resource:?} limit ({limit})")]
    ResourceLimit {
        /// The exhausted bound.
        resource: RewriteResource,
        /// The configured maximum.
        limit: usize,
    },
    /// Rebuilding an expression made an integer power undefined.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The internal matcher rejected an unsupported pattern form.
    #[error("unsupported internal pattern: {0}")]
    UnsupportedPattern(String),
}

impl From<RewriteError> for ExprMatchError {
    fn from(error: RewriteError) -> Self {
        match error {
            RewriteError::ResourceLimit { resource, limit } => {
                Self::ResourceLimit { resource, limit }
            }
            RewriteError::Expression(error) => Self::Expression(error),
            RewriteError::UnsupportedPattern(name) => Self::UnsupportedPattern(name),
        }
    }
}

/// The expression produced by one bounded bottom-up pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RewritePass {
    /// The output expression after one pass.
    pub expression: Expr,
    /// Number of rule applications in this pass.
    pub rewrites: usize,
    /// Work units consumed by this pass.
    pub work: usize,
    /// Expression/guard nodes inspected by this pass.
    pub nodes: usize,
}

/// Why fixed-point rewriting stopped.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RewriteTermination {
    /// A complete pass left the expression unchanged.
    FixedPoint,
    /// A structural cycle repeated an expression seen at an earlier pass.
    CycleDetected {
        /// The zero-based pass at which the repeated expression first appeared.
        first_seen_pass: usize,
    },
    /// A configured pass/node/work/depth bound stopped processing.
    LimitReached {
        /// The exhausted bound.
        resource: RewriteResource,
        /// The configured maximum.
        limit: usize,
    },
}

/// Final bounded fixed-point result, including non-convergent outcomes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RewriteOutcome {
    /// The last fully completed expression; a partial pass is never returned.
    pub expression: Expr,
    /// The fixed point, cycle, or explicit resource-limit reason.
    pub termination: RewriteTermination,
    /// Number of completed passes.
    pub passes: usize,
    /// Number of completed rule applications.
    pub rewrites: usize,
    /// Total work units consumed, including any incomplete pass.
    pub work: usize,
    /// Total expression/guard nodes inspected.
    pub nodes: usize,
}

/// Applies ordered rules once per visited node in one bottom-up pass.
///
/// Children are processed before their parent. The first matching rule replaces
/// each rebuilt node, and that replacement is not visited again in this pass.
///
/// # Errors
/// Returns a resource-limit or expression error; partial output is discarded.
pub fn rewrite_once(
    expression: &Expr,
    rules: &[PatternRewriteRule],
    limits: RewriteLimits,
) -> Result<RewritePass, RewriteError> {
    let mut meter = Meter::new(limits.max_nodes, limits.max_work, limits.max_depth);
    measure_expression(expression, &mut meter)?;
    let compiled = compile_rules(rules, &mut meter)?;
    let (rewritten, rewrites) = rewrite_node(expression, &compiled, 1, &mut meter)?;
    Ok(RewritePass {
        expression: rewritten,
        rewrites,
        work: meter.work,
        nodes: meter.nodes,
    })
}

/// Rewrites to a fixed point, cycle, or explicit resource-limit outcome.
///
/// Each pass has the same bottom-up single-application semantics as rewrite_once.
/// The entire operation shares one cumulative node/work budget and a finite pass
/// bound. A cycle is reported separately; no limit or cycle is silently treated
/// as convergence.
///
/// # Errors
/// Returns an expression error when a rule creates an undefined integer power.
/// Resource exhaustion is returned in RewriteOutcome with the last complete tree.
pub fn rewrite_to_fixed_point(
    expression: &Expr,
    rules: &[PatternRewriteRule],
    limits: RewriteLimits,
) -> Result<RewriteOutcome, RewriteError> {
    let mut meter = Meter::new(limits.max_nodes, limits.max_work, limits.max_depth);
    let mut current = expression.clone();
    let compiled = match (|| {
        measure_expression(expression, &mut meter)?;
        compile_rules(rules, &mut meter)
    })() {
        Ok(compiled) => compiled,
        Err(RewriteError::ResourceLimit { resource, limit }) => {
            return Ok(RewriteOutcome {
                expression: current,
                termination: RewriteTermination::LimitReached { resource, limit },
                passes: 0,
                rewrites: 0,
                work: meter.work,
                nodes: meter.nodes,
            });
        }
        Err(error) => return Err(error),
    };
    let mut rewrites = 0usize;
    let mut seen = HashMap::<u64, Vec<(Expr, usize)>>::new();
    remember_expression(&mut seen, &current, 0);

    for pass in 1..=limits.max_passes {
        let next = match rewrite_node(&current, &compiled, 1, &mut meter) {
            Ok((next, pass_rewrites)) => {
                rewrites = rewrites.saturating_add(pass_rewrites);
                next
            }
            Err(RewriteError::ResourceLimit { resource, limit }) => {
                return Ok(RewriteOutcome {
                    expression: current,
                    termination: RewriteTermination::LimitReached { resource, limit },
                    passes: pass - 1,
                    rewrites,
                    work: meter.work,
                    nodes: meter.nodes,
                });
            }
            Err(error) => return Err(error),
        };

        if next == current {
            return Ok(RewriteOutcome {
                expression: next,
                termination: RewriteTermination::FixedPoint,
                passes: pass,
                rewrites,
                work: meter.work,
                nodes: meter.nodes,
            });
        }
        if let Some(first_seen_pass) = find_expression(&seen, &next) {
            return Ok(RewriteOutcome {
                expression: next,
                termination: RewriteTermination::CycleDetected { first_seen_pass },
                passes: pass,
                rewrites,
                work: meter.work,
                nodes: meter.nodes,
            });
        }
        current = next;
        remember_expression(&mut seen, &current, pass);
    }

    Ok(RewriteOutcome {
        expression: current,
        termination: RewriteTermination::LimitReached {
            resource: RewriteResource::Passes,
            limit: limits.max_passes,
        },
        passes: limits.max_passes,
        rewrites,
        work: meter.work,
        nodes: meter.nodes,
    })
}

#[derive(Clone, Copy)]
struct Meter {
    max_nodes: usize,
    max_work: usize,
    max_depth: usize,
    nodes: usize,
    work: usize,
}

impl Meter {
    fn new(max_nodes: usize, max_work: usize, max_depth: usize) -> Self {
        Self {
            max_nodes,
            max_work,
            max_depth,
            nodes: 0,
            work: 0,
        }
    }

    fn add_work(&mut self, amount: usize) -> Result<(), RewriteError> {
        let next = self.work.saturating_add(amount);
        if next > self.max_work {
            return Err(RewriteError::ResourceLimit {
                resource: RewriteResource::Work,
                limit: self.max_work,
            });
        }
        self.work = next;
        Ok(())
    }

    fn visit_node(&mut self, depth: usize) -> Result<(), RewriteError> {
        if depth > self.max_depth {
            return Err(RewriteError::ResourceLimit {
                resource: RewriteResource::Depth,
                limit: self.max_depth,
            });
        }
        if self.nodes >= self.max_nodes {
            return Err(RewriteError::ResourceLimit {
                resource: RewriteResource::Nodes,
                limit: self.max_nodes,
            });
        }
        self.add_work(1)?;
        self.nodes += 1;
        Ok(())
    }

    fn remaining_work(&self) -> usize {
        self.max_work.saturating_sub(self.work)
    }
}

enum Inspection<'a> {
    Expr(&'a Expr, usize),
    Condition(&'a DomainCondition, usize),
}

fn measure_expression(expression: &Expr, meter: &mut Meter) -> Result<(), RewriteError> {
    let mut pending = vec![Inspection::Expr(expression, 1)];
    while let Some(item) = pending.pop() {
        match item {
            Inspection::Expr(value, depth) => {
                meter.visit_node(depth)?;
                pending.extend(
                    value
                        .children()
                        .iter()
                        .map(|child| Inspection::Expr(child, depth + 1)),
                );
                pending.extend(
                    value
                        .domain_conditions()
                        .iter()
                        .map(|condition| Inspection::Condition(condition, depth + 1)),
                );
            }
            Inspection::Condition(condition, depth) => {
                meter.visit_node(depth)?;
                match condition {
                    DomainCondition::NonZero(value) => {
                        pending.push(Inspection::Expr(value, depth + 1));
                    }
                    DomainCondition::Predicate { args, .. } => {
                        pending.extend(args.iter().map(|arg| Inspection::Expr(arg, depth + 1)));
                    }
                }
            }
        }
    }
    Ok(())
}

fn value_symbols(expression: &Expr) -> BTreeSet<Symbol> {
    let mut symbols = BTreeSet::new();
    let mut pending = vec![expression];
    let mut visited = HashSet::<Expr>::new();
    while let Some(value) = pending.pop() {
        if !visited.insert(value.clone()) {
            continue;
        }
        if let Some(symbol) = value.as_symbol() {
            symbols.insert(symbol.clone());
        }
        pending.extend(value.children());
    }
    symbols
}

struct CompiledRule {
    rule: PatternRewriteRule,
    pattern: CorePattern,
}

fn compile_rules(
    rules: &[PatternRewriteRule],
    meter: &mut Meter,
) -> Result<Vec<CompiledRule>, RewriteError> {
    let mut compiled = Vec::with_capacity(rules.len());
    for rule in rules {
        measure_expression(&rule.pattern.expression, meter)?;
        measure_expression(&rule.replacement, meter)?;
        let pattern = compile_pattern(&rule.pattern.expression, &rule.pattern.variables, meter, 1)?;
        compiled.push(CompiledRule {
            rule: rule.clone(),
            pattern,
        });
    }
    Ok(compiled)
}

fn rewrite_node(
    expression: &Expr,
    rules: &[CompiledRule],
    depth: usize,
    meter: &mut Meter,
) -> Result<(Expr, usize), RewriteError> {
    meter.visit_node(depth)?;
    let (rebuilt, mut rewrites) = match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) | ExprView::RationalPow { .. } => {
            (expression.clone(), 0)
        }
        ExprView::Add(terms) => {
            let mut changed_terms = Vec::with_capacity(terms.len());
            let mut count = 0usize;
            for term in terms {
                let (rewritten, child_count) = rewrite_node(term, rules, depth + 1, meter)?;
                changed_terms.push(rewritten);
                count = count.saturating_add(child_count);
            }
            (Expr::add(changed_terms), count)
        }
        ExprView::Mul(factors) => {
            let mut changed_factors = Vec::with_capacity(factors.len());
            let mut count = 0usize;
            for factor in factors {
                let (rewritten, child_count) = rewrite_node(factor, rules, depth + 1, meter)?;
                changed_factors.push(rewritten);
                count = count.saturating_add(child_count);
            }
            (Expr::mul(changed_factors), count)
        }
        ExprView::Pow { base, exponent } => {
            let (rewritten_base, child_count) = rewrite_node(base, rules, depth + 1, meter)?;
            (Expr::pow(rewritten_base, exponent.clone())?, child_count)
        }
        ExprView::Function { function, args } => {
            let mut changed_args = Vec::with_capacity(args.len());
            let mut count = 0usize;
            for argument in args {
                let (rewritten, child_count) = rewrite_node(argument, rules, depth + 1, meter)?;
                changed_args.push(rewritten);
                count = count.saturating_add(child_count);
            }
            (Expr::apply(function.name(), changed_args), count)
        }
    };

    let rebuilt = rebuilt.with_conditions(expression.domain_conditions().iter().cloned());
    for rule in rules {
        let Some(matched) = match_compiled(&rule.rule.pattern, &rule.pattern, &rebuilt, meter)
            .map_err(map_expr_match_error)?
        else {
            continue;
        };
        let replacements = substitution_map(
            &rule.rule.replacement,
            &rule.rule.pattern.variables,
            &matched.bindings,
        );
        let replacement = crate::substitute(&rule.rule.replacement, &replacements)?
            .with_conditions(expression.domain_conditions().iter().cloned())
            .with_conditions(rebuilt.domain_conditions().iter().cloned());
        measure_expression(&replacement, meter)?;
        rewrites = rewrites.saturating_add(1);
        return Ok((replacement, rewrites));
    }
    Ok((rebuilt, rewrites))
}

fn map_expr_match_error(error: ExprMatchError) -> RewriteError {
    match error {
        ExprMatchError::ResourceLimit { resource, limit } => {
            RewriteError::ResourceLimit { resource, limit }
        }
        ExprMatchError::Expression(error) => RewriteError::Expression(error),
        ExprMatchError::UnsupportedPattern(name) => RewriteError::UnsupportedPattern(name),
    }
}

fn remember_expression(
    seen: &mut HashMap<u64, Vec<(Expr, usize)>>,
    expression: &Expr,
    pass: usize,
) {
    seen.entry(expression_fingerprint(expression))
        .or_default()
        .push((expression.clone(), pass));
}

fn find_expression(seen: &HashMap<u64, Vec<(Expr, usize)>>, expression: &Expr) -> Option<usize> {
    seen.get(&expression_fingerprint(expression))?
        .iter()
        .find_map(|(previous, pass)| (previous == expression).then_some(*pass))
}

fn expression_fingerprint(expression: &Expr) -> u64 {
    let mut hasher = DefaultHasher::new();
    expression.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::expr::{DomainCondition, Expr, Symbol};
    use crate::math::differentiate;

    use super::*;

    fn pattern(expression: Expr, variables: &[&str]) -> ExprPattern {
        ExprPattern::new(expression, variables.iter().map(Symbol::new))
            .expect("variables occur in pattern value")
    }

    fn literal_rule(left: &str, right: &str) -> PatternRewriteRule {
        PatternRewriteRule::new(pattern(Expr::symbol(left), &[]), Expr::symbol(right))
    }

    #[test]
    fn ac_matching_is_commutative_and_symbol_bindings_are_consistent() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sum_pattern = pattern(Expr::add([x.clone(), y.clone()]), &["x", "y"]);
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let matched = match_expr(
            &sum_pattern,
            &Expr::add([b.clone(), a.clone()]),
            ExprMatchLimits::default(),
        )
        .unwrap()
        .expect("AC operands match in either order");
        assert_eq!(
            BTreeSet::from([
                matched.bindings.get(&Symbol::new("x")).unwrap().clone(),
                matched.bindings.get(&Symbol::new("y")).unwrap().clone(),
            ]),
            BTreeSet::from([a, b])
        );

        let repeated = pattern(Expr::apply("f", [x.clone(), x]), &["x"]);
        assert!(
            match_expr(
                &repeated,
                &Expr::apply("f", [Expr::integer(7), Expr::integer(7)]),
                ExprMatchLimits::default(),
            )
            .unwrap()
            .is_some()
        );
        assert!(
            match_expr(
                &repeated,
                &Expr::apply("f", [Expr::integer(7), Expr::integer(8)]),
                ExprMatchLimits::default(),
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn literal_mismatch_and_guard_obligations_are_explicit() {
        let x = Expr::symbol("x");
        let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
        let inverse_pattern = pattern(inverse, &["x"]);
        let y = Expr::symbol("y");
        let matched = match_expr(
            &inverse_pattern,
            &Expr::pow(y.clone(), -1).unwrap(),
            ExprMatchLimits::default(),
        )
        .unwrap()
        .expect("the substituted nonzero guard is present");
        assert_eq!(matched.bindings.get(&Symbol::new("x")), Some(&y));

        let guarded_pattern = Expr::symbol("a")
            .with_domain_condition(DomainCondition::NonZero(Expr::symbol("required")));
        let guarded_pattern = pattern(guarded_pattern, &["a"]);
        assert!(
            match_expr(
                &guarded_pattern,
                &Expr::symbol("value"),
                ExprMatchLimits::default(),
            )
            .unwrap()
            .is_none()
        );

        let guarded_x = x
            .clone()
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        let nested_guard = pattern(Expr::apply("f", [guarded_x]), &["x"]);
        let subject_with_guard = Expr::apply("f", [y.clone()])
            .with_domain_condition(DomainCondition::NonZero(y.clone()));
        assert!(
            match_expr(
                &nested_guard,
                &subject_with_guard,
                ExprMatchLimits::default(),
            )
            .unwrap()
            .is_some()
        );
        assert!(
            match_expr(
                &nested_guard,
                &Expr::apply("f", [y.clone()]),
                ExprMatchLimits::default(),
            )
            .unwrap()
            .is_none()
        );
        assert!(ExprPattern::new(Expr::symbol("x"), [Symbol::new("missing")]).is_err());
    }

    #[test]
    fn matcher_reports_node_work_and_depth_exhaustion() {
        let x = Expr::symbol("x");
        let simple = pattern(x.clone(), &["x"]);
        assert!(matches!(
            match_expr(
                &simple,
                &Expr::symbol("y"),
                ExprMatchLimits {
                    max_nodes: 1,
                    ..ExprMatchLimits::default()
                }
            ),
            Err(ExprMatchError::ResourceLimit {
                resource: RewriteResource::Nodes,
                ..
            })
        ));
        assert!(matches!(
            match_expr(
                &simple,
                &Expr::symbol("y"),
                ExprMatchLimits {
                    max_work: 2,
                    ..ExprMatchLimits::default()
                }
            ),
            Err(ExprMatchError::ResourceLimit {
                resource: RewriteResource::Work,
                ..
            })
        ));
        let nested = pattern(Expr::apply("f", [x]), &["x"]);
        assert!(matches!(
            match_expr(
                &nested,
                &Expr::apply("f", [Expr::symbol("y")]),
                ExprMatchLimits {
                    max_depth: 1,
                    ..ExprMatchLimits::default()
                }
            ),
            Err(ExprMatchError::ResourceLimit {
                resource: RewriteResource::Depth,
                ..
            })
        ));
    }

    #[test]
    fn one_pass_rewrites_bottom_up_and_preserves_guards() {
        let x = Expr::symbol("x");
        let rule = PatternRewriteRule::new(pattern(Expr::apply("f", [x.clone()]), &["x"]), x);
        let target = Expr::apply("f", [Expr::symbol("y")])
            .with_domain_condition(DomainCondition::NonZero(Expr::symbol("z")));
        let pass = rewrite_once(&target, &[rule], RewriteLimits::default()).unwrap();
        assert_eq!(
            pass.expression,
            Expr::symbol("y").with_domain_condition(DomainCondition::NonZero(Expr::symbol("z")),)
        );
        assert_eq!(pass.rewrites, 1);

        let bottom_up_rules = [
            literal_rule("a", "b"),
            PatternRewriteRule::new(
                pattern(Expr::apply("f", [Expr::symbol("b")]), &[]),
                Expr::symbol("c"),
            ),
        ];
        let bottom_up = rewrite_once(
            &Expr::apply("f", [Expr::symbol("a")]),
            &bottom_up_rules,
            RewriteLimits::default(),
        )
        .unwrap();
        assert_eq!(bottom_up.expression, Expr::symbol("c"));
        assert_eq!(bottom_up.rewrites, 2);
    }

    #[test]
    fn single_pass_uses_first_rule_and_fixed_point_reaches_next_form() {
        let rules = [literal_rule("a", "b"), literal_rule("b", "c")];
        let once = rewrite_once(&Expr::symbol("a"), &rules, RewriteLimits::default()).unwrap();
        assert_eq!(once.expression, Expr::symbol("b"));
        let outcome =
            rewrite_to_fixed_point(&Expr::symbol("a"), &rules, RewriteLimits::default()).unwrap();
        assert_eq!(outcome.expression, Expr::symbol("c"));
        assert_eq!(outcome.termination, RewriteTermination::FixedPoint);
    }

    #[test]
    fn fixed_point_reports_cycles_pass_limits_and_work_limits() {
        let cycle = [literal_rule("x", "y"), literal_rule("y", "x")];
        let outcome =
            rewrite_to_fixed_point(&Expr::symbol("x"), &cycle, RewriteLimits::default()).unwrap();
        assert_eq!(
            outcome.termination,
            RewriteTermination::CycleDetected { first_seen_pass: 0 }
        );

        let x = Expr::symbol("x");
        let growth = [PatternRewriteRule::new(
            pattern(x.clone(), &["x"]),
            Expr::apply("f", [x]),
        )];
        let limited = rewrite_to_fixed_point(
            &Expr::symbol("a"),
            &growth,
            RewriteLimits {
                max_passes: 3,
                ..RewriteLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            limited.termination,
            RewriteTermination::LimitReached {
                resource: RewriteResource::Passes,
                limit: 3
            }
        );

        let no_work = rewrite_to_fixed_point(
            &Expr::symbol("a"),
            &[],
            RewriteLimits {
                max_work: 0,
                ..RewriteLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            no_work.termination,
            RewriteTermination::LimitReached {
                resource: RewriteResource::Work,
                limit: 0
            }
        );

        let no_nodes = rewrite_to_fixed_point(
            &Expr::symbol("a"),
            &[],
            RewriteLimits {
                max_nodes: 0,
                ..RewriteLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            no_nodes.termination,
            RewriteTermination::LimitReached {
                resource: RewriteResource::Nodes,
                limit: 0
            }
        );

        assert!(matches!(
            rewrite_once(
                &Expr::apply("f", [Expr::symbol("a")]),
                &[],
                RewriteLimits {
                    max_depth: 1,
                    ..RewriteLimits::default()
                }
            ),
            Err(RewriteError::ResourceLimit {
                resource: RewriteResource::Depth,
                limit: 1
            })
        ));
    }

    #[test]
    fn rewritten_expression_is_consumed_by_math_differentiation() {
        let x = Expr::symbol("x");
        let square_pattern = pattern(Expr::apply("Square", [x.clone()]), &["x"]);
        let rule = PatternRewriteRule::new(square_pattern, Expr::pow(x.clone(), 2).unwrap());
        let input = Expr::apply("Square", [x.clone()]);
        let rewritten = rewrite_once(&input, &[rule], RewriteLimits::default())
            .unwrap()
            .expression;
        assert_eq!(rewritten, Expr::pow(x.clone(), 2).unwrap());
        assert_eq!(
            differentiate(&rewritten, &Symbol::new("x")).unwrap(),
            Expr::mul([Expr::integer(2), x])
        );
    }
}
