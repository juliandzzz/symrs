//! Simultaneous pattern-based replacement of value subexpressions.
//!
//! A [RewriteRuleSpec] pairs a [Pattern] with a right-hand side [Replacement].
//! [replace_all] performs one top-down, outermost-first pass: every matched
//! site is replaced simultaneously with the values captured in the original
//! expression, and replacement results are not revisited. Traversal and match
//! policy (levels, budgets, sequence greediness) comes from [MatchOptions];
//! symbol spelling and attributes come from the [SymbolRegistry].

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use num_traits::One;
use thiserror::Error;

use crate::pattern::{
    ExprHead, LocatedMatch, MatchError, MatchOptions, Pattern, PatternCondition, Sites,
    match_all_iter, match_at_site,
};
use crate::{Expr, ExprError, ExprView, SymbolRegistry};

/// Reasons a rewrite rule cannot be applied or a replacement cannot be built.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RewriteError {
    /// Transformation was interrupted.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The pattern matcher reported an unsupported construct or exhausted its budget.
    #[error(transparent)]
    Match(#[from] MatchError),
    /// Rebuilding a power failed because the retained exponent is undefined.
    #[error(transparent)]
    Expr(ExprError),
    /// The right-hand side referenced a capture name the match did not bind.
    #[error("replacement placeholder '{0}' is not bound by the match")]
    UnboundPlaceholder(String),
    /// A sequence capture was used where one expression is required.
    #[error("sequence placeholder '{0}' cannot be used as a single expression")]
    SequencePlaceholder(String),
    /// A sequence capture cannot be spliced into the replacement root.
    #[error("sequence placeholder '{0}' cannot be spliced at the replacement root")]
    SequenceAtRoot(String),
    /// The head has no value representation that can be built from children.
    #[error("cannot reconstruct expression head '{0:?}' from replacement children")]
    UnsupportedHead(ExprHead),
    /// A node's children did not have the arity its head requires.
    #[error("replacement for head '{head:?}' needs {expected} children, got {actual}")]
    Arity {
        /// The head being reconstructed.
        head: ExprHead,
        /// The required number of children.
        expected: usize,
        /// The number supplied by the replacement.
        actual: usize,
    },
    /// A power node was given a non-rational exponent expression.
    #[error("power replacement requires an exact rational exponent")]
    NonRationalExponent,
    /// A pattern construct is not meaningful on the right-hand side.
    #[error("unsupported replacement construct: {0}")]
    UnsupportedReplacement(String),
}

impl From<ExprError> for RewriteError {
    fn from(error: ExprError) -> Self {
        match error {
            ExprError::Cancelled(reason) => Self::Cancelled(reason),
            other => Self::Expr(other),
        }
    }
}

/// The right-hand side of a rewrite rule.
///
/// A replacement is either a template (a [Pattern] whose captures are
/// substituted, with sequence captures spliced into argument lists), a
/// computed expression, a function over the whole match, or a structural
/// reconstruction from an [ExprHead] and child replacements.
#[derive(Clone)]
pub struct Replacement {
    kind: ReplacementKind,
}

impl Replacement {
    /// Applies transform to the scalar expression captured as name.
    #[must_use]
    pub fn binding_transform(
        name: impl Into<String>,
        transform: impl Fn(&Expr, &SymbolRegistry) -> Result<Expr, RewriteError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            kind: ReplacementKind::BindingTransform {
                name: name.into(),
                transform: Arc::new(transform),
            },
        }
    }

    /// Builds an expression from a head and replacement children.
    ///
    /// Sequence-valued children are spliced into the argument list. Composite
    /// heads (Add, Mul, Power, and functions) are constructed with their
    /// canonical identity and normalization rules.
    #[must_use]
    pub fn node(head: ExprHead, children: Vec<Replacement>) -> Self {
        Self {
            kind: ReplacementKind::Node { head, children },
        }
    }

    /// Computes the replacement from the complete [LocatedMatch].
    #[must_use]
    pub fn from_fn(
        compute: impl Fn(&LocatedMatch) -> Result<Expr, RewriteError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            kind: ReplacementKind::Computed(Arc::new(compute)),
        }
    }

    /// Evaluates the replacement for one match, applying the match sign.
    fn evaluate(
        &self,
        matched: &LocatedMatch,
        registry: &SymbolRegistry,
    ) -> Result<Expr, RewriteError> {
        let mut result = self.evaluate_value(matched, registry)?.into_expr()?;
        let sign = matched.sign();
        if sign != 1 {
            result = Expr::mul([Expr::integer(i32::from(sign)), result]);
        }
        Ok(result)
    }

    fn evaluate_value(
        &self,
        matched: &LocatedMatch,
        registry: &SymbolRegistry,
    ) -> Result<Evaluated, RewriteError> {
        match &self.kind {
            ReplacementKind::Template(pattern) => evaluate_template(pattern, matched),
            ReplacementKind::BindingTransform { name, transform } => {
                let Some(value) = matched.scalar(name) else {
                    return Err(if matched.sequence(name).is_some() {
                        RewriteError::SequencePlaceholder(name.clone())
                    } else {
                        RewriteError::UnboundPlaceholder(name.clone())
                    });
                };
                Ok(Evaluated::Expr(transform(value, registry)?))
            }
            ReplacementKind::Computed(compute) => Ok(Evaluated::Expr(compute(matched)?)),
            ReplacementKind::Node { head, children } => {
                let mut arguments = Vec::new();
                for child in children {
                    match child.evaluate_value(matched, registry)? {
                        Evaluated::Expr(expression) => arguments.push(expression),
                        Evaluated::Sequence(_, expressions) => arguments.extend(expressions),
                    }
                }
                Ok(Evaluated::Expr(build_node(head, arguments)?))
            }
        }
    }
}

impl From<Expr> for Replacement {
    fn from(value: Expr) -> Self {
        Self {
            kind: ReplacementKind::Template(Pattern::Literal(value)),
        }
    }
}

impl From<&Expr> for Replacement {
    fn from(value: &Expr) -> Self {
        Self::from(value.clone())
    }
}

impl From<Pattern> for Replacement {
    fn from(value: Pattern) -> Self {
        Self {
            kind: ReplacementKind::Template(value),
        }
    }
}

impl fmt::Debug for Replacement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ReplacementKind::Template(pattern) => {
                formatter.debug_tuple("Template").field(pattern).finish()
            }
            ReplacementKind::BindingTransform { name, .. } => formatter
                .debug_struct("BindingTransform")
                .field("name", name)
                .finish_non_exhaustive(),
            ReplacementKind::Computed(_) => formatter.write_str("Computed(..)"),
            ReplacementKind::Node { head, children } => formatter
                .debug_struct("Node")
                .field("head", head)
                .field("children", children)
                .finish(),
        }
    }
}

/// One local rewrite rule: a pattern, its replacement, and an optional condition.
#[derive(Clone)]
pub struct RewriteRuleSpec {
    pattern: Pattern,
    replacement: Replacement,
    condition: Option<PatternCondition>,
}

impl fmt::Debug for RewriteRuleSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RewriteRuleSpec")
            .field("pattern", &self.pattern)
            .field("replacement", &self.replacement)
            .field("has_condition", &self.condition.is_some())
            .finish()
    }
}

impl RewriteRuleSpec {
    /// Creates a rule that replaces every accepted occurrence of pattern.
    pub fn new(pattern: Pattern, rhs: impl Into<Replacement>) -> Self {
        Self {
            pattern,
            replacement: rhs.into(),
            condition: None,
        }
    }

    /// Adds a condition that every accepted match must satisfy.
    #[must_use]
    pub fn with_condition(mut self, condition: PatternCondition) -> Self {
        self.condition = Some(match self.condition.take() {
            Some(previous) => PatternCondition::And(vec![previous, condition]),
            None => condition,
        });
        self
    }

    fn first_match(
        &self,
        expression: &Expr,
        path: &[usize],
        registry: &SymbolRegistry,
        options: &MatchOptions,
    ) -> Result<Option<Expr>, RewriteError> {
        let Some(matched) = match_at_site(
            &self.pattern,
            expression,
            registry,
            options,
            self.condition.as_ref(),
        )?
        else {
            return Ok(None);
        };
        let matched = if self.replacement.uses_path() {
            matched.at_path(path)
        } else {
            matched
        };
        Ok(Some(self.replacement.evaluate(&matched, registry)?))
    }
}

/// Replaces every outermost occurrence of the rule pattern in one pass.
///
/// Matches are visited top-down; a replaced site is not searched again, so
/// overlapping nested matches are resolved in favour of the outermost one.
/// Reconstruction keeps the domain guards of every rebuilt node, and a root
/// replacement keeps the input expression's guards.
pub fn replace_all(
    expression: &Expr,
    rule: &RewriteRuleSpec,
    registry: &SymbolRegistry,
    options: &MatchOptions,
) -> Result<Expr, RewriteError> {
    replace_multiple(expression, std::slice::from_ref(rule), registry, options)
}

/// Replaces the first accepted occurrence in root-first depth-first order.
///
/// The input is returned unchanged when the pattern does not match.
pub fn replace_once(
    expression: &Expr,
    rule: &RewriteRuleSpec,
    registry: &SymbolRegistry,
    options: &MatchOptions,
) -> Result<Expr, RewriteError> {
    let mut sites = Sites::new(expression, options);
    while let Some((path, site)) = sites.next() {
        if let Some(replacement) = rule.first_match(site, path, registry, options)? {
            return replace_at(expression, path, replacement);
        }
    }
    Ok(expression.clone())
}

/// Replaces all outermost occurrences of several rules in one pass.
///
/// At each site the rules are tried in slice order and the first accepted one
/// wins; that site is then not searched further.
pub fn replace_multiple(
    expression: &Expr,
    rules: &[RewriteRuleSpec],
    registry: &SymbolRegistry,
    options: &MatchOptions,
) -> Result<Expr, RewriteError> {
    if rules.is_empty() {
        return Ok(expression.clone());
    }
    let mut pass = ReplacementPass {
        rules,
        registry,
        options,
        memo: HashMap::new(),
    };
    let (result, _) = pass.visit(expression, &mut Vec::new())?;
    Ok(match result {
        Some(value) => value.with_conditions(expression.domain_conditions().iter().cloned()),
        None => expression.clone(),
    })
}

/// Yields one expression per distinct single-site replacement of the rule.
///
/// Each result is derived from the original input with exactly one accepted
/// occurrence replaced. Equal results produced by different matches are
/// yielded once, in root-first depth-first match order.
pub fn replace_iter<'a>(
    expression: &'a Expr,
    rule: &'a RewriteRuleSpec,
    registry: &'a SymbolRegistry,
    options: &'a MatchOptions,
) -> impl Iterator<Item = Result<Expr, RewriteError>> + 'a {
    let mut seen = std::collections::BTreeSet::new();
    match_all_iter(
        &rule.pattern,
        expression,
        registry,
        options,
        rule.condition.as_ref(),
    )
    .filter_map(move |item| {
        let matched = match item {
            Ok(matched) => matched,
            Err(error) => return Some(Err(RewriteError::Match(error))),
        };
        let replacement = match rule.replacement.evaluate(&matched, registry) {
            Ok(replacement) => replacement,
            Err(error) => return Some(Err(error)),
        };
        let result = match replace_at(expression, matched.path(), replacement) {
            Ok(result) => result,
            Err(error) => return Some(Err(error)),
        };
        seen.insert(result.clone()).then_some(Ok(result))
    })
}

type BindingTransform =
    Arc<dyn Fn(&Expr, &SymbolRegistry) -> Result<Expr, RewriteError> + Send + Sync>;

type ComputedReplacement = Arc<dyn Fn(&LocatedMatch) -> Result<Expr, RewriteError> + Send + Sync>;

#[derive(Clone)]
enum ReplacementKind {
    Template(Pattern),
    BindingTransform {
        name: String,
        transform: BindingTransform,
    },
    Computed(ComputedReplacement),
    Node {
        head: ExprHead,
        children: Vec<Replacement>,
    },
}

/// A computed RHS can inspect the complete path, even when nested in a template.
impl Replacement {
    fn uses_path(&self) -> bool {
        match &self.kind {
            ReplacementKind::Computed(_) => true,
            ReplacementKind::Node { children, .. } => children.iter().any(Self::uses_path),
            ReplacementKind::Template(_) | ReplacementKind::BindingTransform { .. } => false,
        }
    }
}

struct ReplacementPass<'a> {
    rules: &'a [RewriteRuleSpec],
    registry: &'a SymbolRegistry,
    options: &'a MatchOptions,
    memo: HashMap<(usize, usize), Option<Expr>>,
}

impl ReplacementPass<'_> {
    fn visit(
        &mut self,
        site: &Expr,
        path: &mut Vec<usize>,
    ) -> Result<(Option<Expr>, bool), RewriteError> {
        let level = path.len();
        let key = self.options.site_key(site, level);
        if let Some(cached) = self.memo.get(&key) {
            return Ok((cached.clone(), false));
        }
        if level >= self.options.min_level {
            for rule in self.rules {
                if let Some(value) = rule.first_match(site, path, self.registry, self.options)? {
                    let uses_path = rule.replacement.uses_path();
                    if !uses_path {
                        self.memo.insert(key, Some(value.clone()));
                    }
                    return Ok((Some(value), uses_path));
                }
            }
        }
        let mut uses_path = false;
        let mut changed = None;
        if self.options.max_level.is_none_or(|max| level < max) {
            for (index, child) in site.children().iter().enumerate() {
                path.push(index);
                let (replacement, depends_on_path) = self.visit(child, path)?;
                path.pop();
                uses_path |= depends_on_path;
                if let Some(replacement) = replacement {
                    changed.get_or_insert_with(|| site.children().to_vec())[index] = replacement;
                }
            }
        }
        let result = changed
            .map(|children| rebuild_node(site, children))
            .transpose()?;
        if !uses_path {
            self.memo.insert(key, result.clone());
        }
        Ok((result, uses_path))
    }
}

/// Only the ancestors on this occurrence path change, not other incoming edges.
fn replace_at(
    expression: &Expr,
    path: &[usize],
    mut replacement: Expr,
) -> Result<Expr, RewriteError> {
    if path.is_empty() {
        return Ok(replacement.with_conditions(expression.domain_conditions().iter().cloned()));
    }
    let mut ancestors = Vec::with_capacity(path.len());
    let mut site = expression;
    for &index in path {
        ancestors.push((site, index));
        site = &site.children()[index];
    }
    for (parent, index) in ancestors.into_iter().rev() {
        let mut children = parent.children().to_vec();
        children[index] = replacement;
        replacement = rebuild_node(parent, children)?;
    }
    Ok(replacement)
}

fn rebuild_node(expression: &Expr, children: Vec<Expr>) -> Result<Expr, RewriteError> {
    let rebuilt = match expression.view() {
        ExprView::Add(_) => Expr::add(children),
        ExprView::Mul(_) => Expr::mul(children),
        ExprView::Function { function, .. } => Expr::apply(function.name(), children),
        ExprView::Pow { exponent, .. } => {
            let [base] =
                <[Expr; 1]>::try_from(children).expect("a power expression has exactly one child");
            Expr::pow(base, exponent.clone())?
        }
        ExprView::RationalPow { exponent, .. } => {
            let [base] = <[Expr; 1]>::try_from(children)
                .expect("a rational power expression has exactly one child");
            Expr::pow_rational(base, exponent.clone())?
        }
        ExprView::Rational(_) | ExprView::Symbol(_) => expression.clone(),
    };
    Ok(rebuilt.with_conditions(expression.domain_conditions().iter().cloned()))
}

fn build_node(head: &ExprHead, children: Vec<Expr>) -> Result<Expr, RewriteError> {
    match head {
        ExprHead::Add => Ok(Expr::add(children)),
        ExprHead::Mul => Ok(Expr::mul(children)),
        ExprHead::Function(name) => Ok(Expr::apply(name, children)),
        ExprHead::Power => {
            let actual = children.len();
            let [base, exponent] =
                <[Expr; 2]>::try_from(children).map_err(|_| RewriteError::Arity {
                    head: ExprHead::Power,
                    expected: 2,
                    actual,
                })?;
            match exponent.as_rational() {
                Some(value) if value.denom().is_one() => {
                    Ok(Expr::pow(base, value.numer().clone())?)
                }
                Some(value) => Ok(Expr::pow_rational(base, value.clone())?),
                None => Err(RewriteError::NonRationalExponent),
            }
        }
        ExprHead::Integer | ExprHead::Rational | ExprHead::Number | ExprHead::Symbol => {
            Err(RewriteError::UnsupportedHead(head.clone()))
        }
    }
}

enum Evaluated {
    Expr(Expr),
    Sequence(String, Vec<Expr>),
}

impl Evaluated {
    fn into_expr(self) -> Result<Expr, RewriteError> {
        match self {
            Self::Expr(expression) => Ok(expression),
            Self::Sequence(name, _) => Err(RewriteError::SequenceAtRoot(name)),
        }
    }
}

fn evaluate_template(pattern: &Pattern, matched: &LocatedMatch) -> Result<Evaluated, RewriteError> {
    match pattern {
        Pattern::Literal(value) => Ok(Evaluated::Expr(value.clone())),
        Pattern::Capture { name, .. } => lookup(matched, name),
        Pattern::Optional { pattern, default } => match evaluate_template(pattern, matched) {
            Err(RewriteError::UnboundPlaceholder(_)) => Ok(Evaluated::Expr(default.clone())),
            other => other,
        },
        Pattern::SeqOne(name) | Pattern::SeqZero(name) => matched
            .sequence(name)
            .map(|values| Evaluated::Sequence(name.clone(), values.to_vec()))
            .ok_or_else(|| RewriteError::UnboundPlaceholder(name.clone())),
        Pattern::Node { head, args } => {
            let mut children = Vec::new();
            for argument in args {
                match evaluate_template(argument, matched)? {
                    Evaluated::Expr(expression) => children.push(expression),
                    Evaluated::Sequence(_, expressions) => children.extend(expressions),
                }
            }
            Ok(Evaluated::Expr(build_node(head, children)?))
        }
        Pattern::Blank { .. } => Err(RewriteError::UnsupportedReplacement(
            "anonymous blank".to_owned(),
        )),
        Pattern::Alt(_) => Err(RewriteError::UnsupportedReplacement(
            "alternative pattern".to_owned(),
        )),
        Pattern::Unsupported(construct) => {
            Err(RewriteError::UnsupportedReplacement(construct.clone()))
        }
    }
}

fn lookup(matched: &LocatedMatch, name: &str) -> Result<Evaluated, RewriteError> {
    if let Some(value) = matched.scalar(name) {
        return Ok(Evaluated::Expr(value.clone()));
    }
    if let Some(values) = matched.sequence(name) {
        return Ok(Evaluated::Sequence(name.to_owned(), values.to_vec()));
    }
    Err(RewriteError::UnboundPlaceholder(name.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DomainCondition;
    use crate::pattern::{find_all_matches, has_match};
    use crate::rewrite::{RewriteRule, rewrite_bottom_up};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Rename(AtomicUsize);
    impl RewriteRule for Rename {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            self.0.fetch_add(1, Ordering::Relaxed);
            (expression == &Expr::symbol("x")).then(|| Expr::symbol("y"))
        }
    }

    #[test]
    fn shared_dag_walks_scale_with_unique_nodes_and_keep_unchanged_edges() {
        let registry = SymbolRegistry::default();
        let options = MatchOptions::default();
        let miss = Pattern::Literal(Expr::symbol("missing"));
        let absent = RewriteRuleSpec::new(miss.clone(), Expr::integer(9));
        let hit = RewriteRuleSpec::new(Pattern::Literal(Expr::symbol("x")), Expr::symbol("y"));
        for depth in [10, 20, 40] {
            let input = (0..depth).fold(Expr::symbol("x"), |e, _| {
                Expr::add([Expr::apply("sin", [e.clone()]), Expr::apply("cos", [e])])
            });
            assert!(!has_match(&miss, &input, &registry, &options, None).unwrap());
            assert!(!crate::pattern::contains_value(&input, &Expr::symbol("z")));
            assert!(
                replace_iter(&input, &absent, &registry, &options)
                    .next()
                    .is_none()
            );
            let once = replace_once(&input, &absent, &registry, &options).unwrap();
            assert!(once.shares_value_node(&input));
            let replaced = replace_all(&input, &hit, &registry, &options).unwrap();
            assert_eq!(replaced.node_count(), 3 * depth + 1);
            assert!(!replaced.contains_symbol(&crate::Symbol::new("x")));
            let rename = Rename(AtomicUsize::new(0));
            let rewritten = rewrite_bottom_up(&input, &rename).unwrap();
            assert_eq!(rename.0.load(Ordering::Relaxed), input.node_count());
            assert!(replaced == rewritten);
            assert_eq!(rewritten.node_count(), input.node_count());
        }
    }

    #[test]
    fn occurrence_paths_survive_shared_matches_and_level_specific_misses() {
        let registry = SymbolRegistry::default();
        let options = MatchOptions::default();
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let wrap = |arg| Expr::apply("g", [arg]);
        let inner = wrap(x.clone());
        let guard = DomainCondition::NonZero(Expr::symbol("z"));
        let input =
            Expr::apply("f", [inner.clone(), inner.clone()]).with_domain_condition(guard.clone());
        let pattern = Pattern::Literal(x.clone());
        let rule = RewriteRuleSpec::new(pattern.clone(), y.clone());
        let paths = find_all_matches(&pattern, &input, &registry, &options, None).unwrap();
        assert_eq!(
            paths.iter().map(LocatedMatch::path).collect::<Vec<_>>(),
            [&[0, 0], &[1, 0]]
        );
        let results = replace_iter(&input, &rule, &registry, &options)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0],
            replace_once(&input, &rule, &registry, &options).unwrap()
        );
        assert_eq!(results[0].children(), &[wrap(y.clone()), inner.clone()]);
        assert_eq!(results[1].children(), &[inner.clone(), wrap(y.clone())]);
        let numbered = RewriteRuleSpec::new(
            pattern.clone(),
            Replacement::node(
                ExprHead::Function("n".to_owned()),
                vec![Replacement::from_fn(|m| Ok(Expr::integer(m.path()[0])))],
            ),
        );
        let all = replace_multiple(&input, &[numbered, rule.clone()], &registry, &options).unwrap();
        assert_eq!(all.domain_conditions(), &[guard]);
        assert_eq!(
            all.children(),
            &[0, 1].map(|i| wrap(Expr::apply("n", [Expr::integer(i)])))
        );
        let uneven = Expr::apply("f", [wrap(inner.clone()), inner.clone()]);
        for level in [2, 3] {
            let bounded = MatchOptions {
                min_level: level,
                max_level: Some(level),
                ..Default::default()
            };
            assert!(has_match(&pattern, &uneven, &registry, &bounded, None).unwrap());
            let result = replace_all(&uneven, &rule, &registry, &bounded).unwrap();
            assert_eq!(
                result,
                replace_once(&uneven, &rule, &registry, &bounded).unwrap()
            );
            assert_ne!(result, uneven);
        }
    }
}
