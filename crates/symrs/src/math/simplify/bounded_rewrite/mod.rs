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

impl ExprMatchLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_nodes: usize::MAX,
            max_work: usize::MAX,
            max_depth: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_nodes(mut self, value: usize) -> Self {
        self.max_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_work(mut self, value: usize) -> Self {
        self.max_work = value;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, value: usize) -> Self {
        self.max_depth = value;
        self
    }
}

impl Default for ExprMatchLimits {
    fn default() -> Self {
        Self::unbounded()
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
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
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

impl RewriteLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_nodes: usize::MAX,
            max_work: usize::MAX,
            max_depth: usize::MAX,
            max_passes: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_nodes(mut self, value: usize) -> Self {
        self.max_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_work(mut self, value: usize) -> Self {
        self.max_work = value;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, value: usize) -> Self {
        self.max_depth = value;
        self
    }

    #[must_use]
    pub const fn with_max_passes(mut self, value: usize) -> Self {
        self.max_passes = value;
        self
    }
}

impl Default for RewriteLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// A rewrite-engine error for one-pass processing.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RewriteError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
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
            RewriteError::Cancelled(error) => Self::Cancelled(error),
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
    meter.measure_expression(expression)?;
    let compiled = compile_rules(rules, &mut meter)?;
    let (rewritten, rewrites) =
        rewrite_node(expression, &compiled, 1, &mut meter, &mut HashMap::new())?;
    Ok(meter.finish_pass(rewritten, rewrites))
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
        meter.measure_expression(expression)?;
        compile_rules(rules, &mut meter)
    })() {
        Ok(compiled) => compiled,
        Err(RewriteError::ResourceLimit { resource, limit }) => {
            return Ok(meter.finish(
                current,
                RewriteTermination::LimitReached { resource, limit },
                0,
                0,
            ));
        }
        Err(error) => return Err(error),
    };
    let mut rewrites = 0usize;
    let mut seen = HashMap::<u64, Vec<(Expr, usize)>>::new();
    remember_expression(&mut seen, &current, 0);

    for pass in 1..=limits.max_passes {
        let next = match rewrite_node(&current, &compiled, 1, &mut meter, &mut HashMap::new()) {
            Ok((next, pass_rewrites)) => {
                rewrites = rewrites.saturating_add(pass_rewrites);
                next
            }
            Err(RewriteError::ResourceLimit { resource, limit }) => {
                return Ok(meter.finish(
                    current,
                    RewriteTermination::LimitReached { resource, limit },
                    pass - 1,
                    rewrites,
                ));
            }
            Err(error) => return Err(error),
        };

        if next == current {
            return Ok(meter.finish(next, RewriteTermination::FixedPoint, pass, rewrites));
        }
        if let Some(first_seen_pass) = find_expression(&seen, &next) {
            return Ok(meter.finish(
                next,
                RewriteTermination::CycleDetected { first_seen_pass },
                pass,
                rewrites,
            ));
        }
        current = next;
        remember_expression(&mut seen, &current, pass);
    }

    Ok(meter.finish(
        current,
        RewriteTermination::LimitReached {
            resource: RewriteResource::Passes,
            limit: limits.max_passes,
        },
        limits.max_passes,
        rewrites,
    ))
}

struct Meter {
    // Rebuilt candidates and instantiated guards can be temporary. Retain their
    // handles so allocator reuse cannot alias a different subtree in this pass.
    heights: HashMap<usize, (Expr, usize)>,
    max_nodes: usize,
    max_depth: usize,
    nodes: usize,
    work: symrs_core::WorkGuard,
}

impl Meter {
    fn finish(
        self,
        expression: Expr,
        termination: RewriteTermination,
        passes: usize,
        rewrites: usize,
    ) -> RewriteOutcome {
        RewriteOutcome {
            expression,
            termination,
            passes,
            rewrites,
            work: self.work.used(),
            nodes: self.nodes,
        }
    }

    fn finish_pass(self, expression: Expr, rewrites: usize) -> RewritePass {
        RewritePass {
            expression,
            rewrites,
            work: self.work.used(),
            nodes: self.nodes,
        }
    }

    fn matched(&self, bindings: ExprBindings) -> ExprMatchResult {
        ExprMatchResult {
            bindings,
            work: self.work.used(),
            nodes: self.nodes,
        }
    }

    fn new(max_nodes: usize, max_work: usize, max_depth: usize) -> Self {
        Self {
            heights: HashMap::new(),
            max_nodes,
            max_depth,
            nodes: 0,
            work: symrs_core::WorkGuard::with_limit(Some(max_work)),
        }
    }

    fn add_work(&mut self, amount: usize) -> Result<(), RewriteError> {
        self.work.charge(amount).map_err(|error| {
            error.into_error(|limit| RewriteError::ResourceLimit {
                resource: RewriteResource::Work,
                limit,
            })
        })
    }

    fn check_depth(&self, depth: usize) -> Result<(), RewriteError> {
        if depth > self.max_depth {
            return Err(RewriteError::ResourceLimit {
                resource: RewriteResource::Depth,
                limit: self.max_depth,
            });
        }
        Ok(())
    }

    fn visit_node(&mut self, depth: usize) -> Result<(), RewriteError> {
        self.check_depth(depth)?;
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
        self.work.remaining().unwrap_or(usize::MAX)
    }

    fn measure_expression(&mut self, expression: &Expr) -> Result<(), RewriteError> {
        let mut pending = vec![Inspection::Expr(expression, 1)];
        while let Some(item) = pending.pop() {
            match item {
                Inspection::Expr(value, depth) => {
                    self.visit_node(depth)?;
                    if let Some((_, height)) = self.heights.get(&value.value_node_id()) {
                        self.check_depth(depth - 1 + height)?;
                        continue;
                    }
                    pending.push(Inspection::Finish(value));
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
                            .map(|guard| Inspection::Condition(guard, depth + 1)),
                    );
                }
                Inspection::Condition(condition, depth) => {
                    self.visit_node(depth)?;
                    pending.extend(
                        condition_operands(condition)
                            .iter()
                            .map(|arg| Inspection::Expr(arg, depth + 1)),
                    );
                }
                Inspection::Finish(value) => {
                    let height = |child: &Expr| self.heights[&child.value_node_id()].1;
                    let values = value.children().iter().map(height);
                    let guards = value.domain_conditions().iter().map(|guard| {
                        1 + condition_operands(guard)
                            .iter()
                            .map(height)
                            .max()
                            .unwrap_or(0)
                    });
                    let height = 1 + values.chain(guards).max().unwrap_or(0);
                    self.heights
                        .insert(value.value_node_id(), (value.clone(), height));
                }
            }
        }
        Ok(())
    }
}

enum Inspection<'a> {
    Expr(&'a Expr, usize),
    Condition(&'a DomainCondition, usize),
    Finish(&'a Expr),
}

fn condition_operands(condition: &DomainCondition) -> &[Expr] {
    match condition {
        DomainCondition::NonZero(value) => std::slice::from_ref(value),
        DomainCondition::Predicate { args, .. } => args,
    }
}

fn value_symbols(expression: &Expr) -> BTreeSet<Symbol> {
    let mut symbols = BTreeSet::new();
    let mut pending = vec![expression];
    let mut visited = HashSet::new();
    while let Some(value) = pending.pop() {
        if !visited.insert(value.value_node_id()) {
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
        meter.measure_expression(&rule.pattern.expression)?;
        meter.measure_expression(&rule.replacement)?;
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
    memo: &mut HashMap<usize, (Expr, usize)>,
) -> Result<(Expr, usize), RewriteError> {
    meter.visit_node(depth)?;
    let id = expression.value_node_id();
    if let Some(result) = memo.get(&id) {
        // Work is shared, but the public rewrite count still includes each occurrence.
        return Ok(result.clone());
    }
    let mut rewrites = 0usize;
    let mut child = |value: &Expr| {
        let (next, count) = rewrite_node(value, rules, depth + 1, meter, memo)?;
        rewrites = rewrites.saturating_add(count);
        Ok::<_, RewriteError>(next)
    };
    let rebuilt = match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => expression.clone(),
        ExprView::Add(terms) => Expr::add(terms.iter().map(child).collect::<Result<Vec<_>, _>>()?),
        ExprView::Mul(factors) => {
            Expr::mul(factors.iter().map(child).collect::<Result<Vec<_>, _>>()?)
        }
        ExprView::Pow { base, exponent } => Expr::pow(child(base)?, exponent.clone())?,
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(child(base)?, exponent.clone())?
        }
        ExprView::Function { function, args } => Expr::apply(
            function.name(),
            args.iter().map(child).collect::<Result<Vec<_>, _>>()?,
        ),
    }
    .with_conditions(expression.domain_conditions().iter().cloned());
    if !rules.is_empty() {
        meter.measure_expression(&rebuilt)?;
    }
    let mut result = rebuilt;
    for rule in rules {
        let Some(matched) = match_compiled(&rule.rule.pattern, &rule.pattern, &result, meter)
            .map_err(map_expr_match_error)?
        else {
            continue;
        };
        let replacements = substitution_map(
            &rule.rule.replacement,
            &rule.rule.pattern.variables,
            &matched.bindings,
        );
        result = crate::substitute(&rule.rule.replacement, &replacements)?
            .with_conditions(result.domain_conditions().iter().cloned());
        meter.measure_expression(&result)?;
        rewrites = rewrites.saturating_add(1);
        break;
    }
    memo.insert(id, (result.clone(), rewrites));
    Ok((result, rewrites))
}

fn map_expr_match_error(error: ExprMatchError) -> RewriteError {
    match error {
        ExprMatchError::ResourceLimit { resource, limit } => {
            RewriteError::ResourceLimit { resource, limit }
        }
        ExprMatchError::Cancelled(error) => RewriteError::Cancelled(error),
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
    fn bounded_rewrite_measures_shared_values_once_per_pass_not_per_rule() {
        let mut rules = (0..16)
            .map(|i| literal_rule(&format!("absent{i}"), "z"))
            .collect::<Vec<_>>();
        rules.push(literal_rule("x", "y"));
        for depth in [10, 20, 40] {
            let input = (0..depth).fold(Expr::symbol("x"), |x, _| {
                Expr::add([Expr::apply("sin", [x.clone()]), Expr::apply("cos", [x])])
            });
            let nodes = input.node_count();
            let limits = RewriteLimits {
                max_nodes: 6 * nodes + 2 * rules.len(),
                max_work: 40 * nodes + 3 * rules.len(),
                ..RewriteLimits::default()
            };
            let pass = rewrite_once(&input, &rules, limits).unwrap();
            assert_eq!(pass.rewrites, 1usize << depth);
            assert_eq!(pass.expression.node_count(), nodes);
            assert!(pass.expression.contains_symbol(&Symbol::new("y")));
            assert!(!pass.expression.contains_symbol(&Symbol::new("x")));
            let fixed = rewrite_to_fixed_point(&input, &rules, RewriteLimits::default()).unwrap();
            assert_eq!(fixed.passes, 2);
            assert_eq!(fixed.rewrites, pass.rewrites);
            assert_eq!(fixed.termination, RewriteTermination::FixedPoint);
            assert!(fixed.expression == pass.expression);
        }
    }

    #[test]
    fn bounded_rewrite_measurement_scales_linearly_on_chains() {
        let rules = [literal_rule("z", "y"), literal_rule("x", "b")];
        for depth in [32, 64, 128] {
            let input = (0..depth).fold(Expr::symbol("x"), |x, _| Expr::apply("f", [x]));
            let pass = rewrite_once(
                &input,
                &rules,
                RewriteLimits {
                    max_nodes: 5 * depth + 12,
                    ..RewriteLimits::default()
                },
            )
            .unwrap();
            assert_eq!(pass.rewrites, 1);
            assert!(pass.expression.contains_symbol(&Symbol::new("b")));
        }
    }

    #[test]
    fn cached_guard_height_still_enforces_depth_at_deeper_occurrences() {
        let shared = Expr::symbol("x")
            .with_domain_condition(DomainCondition::NonZero(Expr::symbol("guard")));
        let nested = Expr::from_structure(
            crate::expr::ExprStructure::Function {
                function: crate::expr::FunctionSymbol::new("g"),
                args: vec![shared.clone()],
            },
            vec![],
        )
        .unwrap();
        let input = Expr::from_structure(
            crate::expr::ExprStructure::Function {
                function: crate::expr::FunctionSymbol::new("pair"),
                args: vec![nested, shared],
            },
            vec![],
        )
        .unwrap();
        let limits = ExprMatchLimits {
            max_depth: 4,
            ..ExprMatchLimits::default()
        };
        assert!(matches!(
            match_expr(&pattern(Expr::symbol("z"), &[]), &input, limits),
            Err(ExprMatchError::ResourceLimit {
                resource: RewriteResource::Depth,
                limit: 4
            })
        ));
    }

    #[test]
    fn rational_power_rewrites_base_and_matches_its_bound_variable() {
        let root = |base| {
            Expr::pow_rational(base, num_rational::BigRational::new(1.into(), 2.into())).unwrap()
        };
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let input = root(x.clone());
        let pass =
            rewrite_once(&input, &[literal_rule("x", "y")], RewriteLimits::default()).unwrap();
        assert_eq!(pass.rewrites, 1);
        assert_eq!(
            pass.expression,
            root(y.clone()).with_conditions(input.domain_conditions().iter().cloned())
        );
        let variable = Symbol::new("x");
        let matched = match_expr(
            &pattern(input, &["x"]),
            &root(y.clone()),
            ExprMatchLimits::default(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(matched.bindings.get(&variable), Some(&y));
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
