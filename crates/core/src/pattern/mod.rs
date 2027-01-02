//! Bounded structural matching over the CAS expression model.

use std::collections::BTreeMap;

use num_traits::One;
use thiserror::Error;

use crate::{ExactConstant, Expr, ExprView};

mod condition;
mod search;
mod walk;

#[cfg(test)]
mod advanced_tests;

pub use condition::{Comparison, ConditionValue, PatternCondition};
pub use walk::{LocatedMatch, MatchIter, find_all_matches, match_all_iter, match_at_site};

pub(crate) use condition::contains_value;
pub(crate) use search::search_with_attributes;
pub(crate) use walk::{Sites, has_match};

/// A value-level expression head understood by the generic matcher.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ExprHead {
    /// An exact integer.
    Integer,
    /// An exact non-integer rational.
    Rational,
    /// Any exact rational number, including integers.
    Number,
    /// A named variable.
    Symbol,
    /// A normalized sum.
    Add,
    /// A normalized product.
    Mul,
    /// An integer or rational power.
    Power,
    /// An application with the named function head.
    Function(String),
}

/// A pattern over exact expressions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Pattern {
    /// An expression matched by structural equality.
    Literal(Expr),
    /// A wildcard with an optional head restriction.
    Blank {
        /// The required head, if any.
        head: Option<ExprHead>,
    },
    /// A subpattern whose match is bound to a name.
    Capture {
        /// The capture name.
        name: String,
        /// The pattern the captured value must match.
        pattern: Box<Self>,
    },
    /// An argument pattern that may match its default when omitted.
    Optional {
        /// The pattern checked against the expression or default.
        pattern: Box<Self>,
        /// The value used when the argument is absent.
        default: Expr,
    },
    /// A node with a matching head and argument list.
    Node {
        /// The required expression head.
        head: ExprHead,
        /// The patterns for the arguments.
        args: Vec<Self>,
    },
    /// One or more arguments, captured as a sequence in an argument list.
    SeqOne(String),
    /// Zero or more arguments, captured as a sequence in an argument list.
    SeqZero(String),
    /// Alternatives, tried in the given order.
    Alt(Vec<Self>),
    /// A construct rejected by the matcher.
    Unsupported(String),
}

impl Pattern {
    /// Creates a named optional wildcard with an explicit default.
    ///
    /// The wildcard matches one operand when present and binds `name` to
    /// `default` when the enclosing matcher omits it.
    pub fn opt_wildcard(name: impl Into<String>, default: Expr) -> Self {
        Self::Optional {
            pattern: Box::new(Self::Capture {
                name: name.into(),
                pattern: Box::new(Self::Blank { head: None }),
            }),
            default,
        }
    }

    /// Creates an optional additive term whose omitted value is zero.
    pub fn opt_add_term(name: impl Into<String>) -> Self {
        Self::opt_wildcard(name, Expr::integer(0))
    }

    /// Creates an optional multiplicative factor whose omitted value is one.
    pub fn opt_mul_factor(name: impl Into<String>) -> Self {
        Self::opt_wildcard(name, Expr::integer(1))
    }

    /// Creates an optional power exponent whose omitted value is one.
    pub fn opt_pow_exp(name: impl Into<String>) -> Self {
        Self::opt_wildcard(name, Expr::integer(1))
    }

    pub(crate) fn requires_search(&self, attributes: &AttributeMap) -> bool {
        let mut pending = Vec::new();
        let mut current = self;
        loop {
            match current {
                Self::SeqOne(_) | Self::SeqZero(_) | Self::Alt(_) => return true,
                Self::Optional { pattern, .. } | Self::Capture { pattern, .. } => {
                    current = pattern;
                    continue;
                }
                Self::Node { head, args } => {
                    // The permutation search separates reordering from associative grouping.
                    if attributes
                        .get(head)
                        .is_some_and(|a| a.commutative && !a.associative)
                    {
                        return true;
                    }
                    pending.extend(args);
                }
                _ => {}
            }
            let Some(next) = pending.pop() else {
                return false;
            };
            current = next;
        }
    }
}

/// Head behavior declared by the caller rather than inferred by the matcher.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HeadAttributes {
    /// Allows a wildcard to group operands under the same head.
    pub associative: bool,
    /// Allows matching arguments without regard to their input order.
    pub commutative: bool,
    /// Canonical expressions may omit trailing identity arguments, as with
    /// Power[base, 1] reducing to base in this CAS.
    pub implicit_suffix: Vec<Expr>,
}

/// Matching properties declared for each expression head.
pub type AttributeMap = BTreeMap<ExprHead, HeadAttributes>;
/// Named capture values from a structural match.
pub type Bindings = BTreeMap<String, Expr>;

/// Limits the matcher work spent on one pattern attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatchLimits {
    /// Maximum number of search states visited.
    pub max_states: usize,
    /// Maximum recursion depth of the search.
    pub max_depth: usize,
}

impl Default for MatchLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl MatchLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_states: usize::MAX,
            max_depth: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_states(mut self, value: usize) -> Self {
        self.max_states = value;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, value: usize) -> Self {
        self.max_depth = value;
        self
    }
}

/// Traversal and search policy for occurrence matching and pattern replacement.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MatchOptions {
    /// Minimum expression level to visit; the root is at level zero.
    pub min_level: usize,
    /// Inclusive maximum level, or no level bound.
    pub max_level: Option<usize>,
    /// Sequence capture names that should try shorter matches first.
    pub non_greedy: std::collections::BTreeSet<String>,
    /// Search budget for each attempted match site.
    pub limits: MatchLimits,
}

/// The result of one match attempt and its deterministic work count.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MatchResult {
    /// Whether an assignment matched.
    pub matched: bool,
    /// The captured values, empty on mismatch.
    pub bindings: Bindings,
    /// The number of search states visited.
    pub states: usize,
}

/// A matching failure that is not an ordinary structural mismatch.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum MatchError {
    /// The pattern contains an unsupported construct.
    #[error("unsupported pattern construct: {0}")]
    UnsupportedPattern(String),
    /// The search exhausted a resource budget.
    #[error("pattern matching exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// The exhausted resource.
        resource: &'static str,
        /// The configured bound for that resource.
        limit: usize,
    },
}

/// Matches one pattern, distinguishing mismatch from unsupported constructs.
pub fn match_pattern(
    pattern: &Pattern,
    expression: &Expr,
    attributes: &AttributeMap,
    limits: MatchLimits,
) -> Result<MatchResult, MatchError> {
    match_pattern_with_bindings(pattern, expression, &Bindings::new(), attributes, limits)
}

/// Matches a pattern against an expression with pre-existing capture values.
///
/// Prebound names are checked by ordinary repeated-capture equality and remain
/// local to the returned result. The supplied binding map is never mutated.
pub fn match_pattern_with_bindings(
    pattern: &Pattern,
    expression: &Expr,
    initial_bindings: &Bindings,
    attributes: &AttributeMap,
    limits: MatchLimits,
) -> Result<MatchResult, MatchError> {
    if pattern.requires_search(attributes) {
        let mut bindings = None;
        let states = search_with_attributes(
            pattern,
            expression,
            attributes,
            limits,
            initial_bindings,
            None,
            &mut |candidate, _| {
                bindings = Some(candidate);
                true
            },
        )?;
        return Ok(MatchResult {
            matched: bindings.is_some(),
            bindings: bindings.unwrap_or_default(),
            states,
        });
    }
    let mut matcher = Matcher {
        attributes,
        limits,
        states: 0,
    };
    let mut bindings = initial_bindings.clone();
    let matched = matcher.matches(pattern, expression, &mut bindings, 0)?;
    Ok(MatchResult {
        matched,
        bindings: if matched { bindings } else { Bindings::new() },
        states: matcher.states,
    })
}

struct Matcher<'a> {
    attributes: &'a AttributeMap,
    limits: MatchLimits,
    states: usize,
}

struct AcMatch<'a> {
    head: &'a ExprHead,
    patterns: &'a [Pattern],
    subjects: &'a [Expr],
}

impl Matcher<'_> {
    fn tick(&mut self, depth: usize) -> Result<(), MatchError> {
        if depth > self.limits.max_depth {
            return Err(MatchError::ResourceLimit {
                resource: "depth",
                limit: self.limits.max_depth,
            });
        }
        self.states = self.states.saturating_add(1);
        if self.states > self.limits.max_states {
            return Err(MatchError::ResourceLimit {
                resource: "states",
                limit: self.limits.max_states,
            });
        }
        Ok(())
    }

    fn matches(
        &mut self,
        pattern: &Pattern,
        expression: &Expr,
        bindings: &mut Bindings,
        depth: usize,
    ) -> Result<bool, MatchError> {
        self.tick(depth)?;
        match pattern {
            Pattern::Literal(value) => Ok(value == expression),
            Pattern::Blank { head } => Ok(head
                .as_ref()
                .is_none_or(|expected| head_matches(expression, expected))),
            Pattern::Capture { name, pattern } => {
                if !self.matches(pattern, expression, bindings, depth + 1)? {
                    return Ok(false);
                }
                match bindings.get(name) {
                    Some(previous) => Ok(previous == expression),
                    None => {
                        bindings.insert(name.clone(), expression.clone());
                        Ok(true)
                    }
                }
            }
            Pattern::Optional { pattern, .. } => {
                self.matches(pattern, expression, bindings, depth + 1)
            }
            Pattern::Node { head, args } => {
                let attributes = self.attributes.get(head).cloned().unwrap_or_default();
                let Some(subject_args) = arguments_for_head(expression, head, &attributes) else {
                    return Ok(false);
                };
                if attributes.associative && attributes.commutative {
                    let ac_match = AcMatch {
                        head,
                        patterns: args,
                        subjects: &subject_args,
                    };
                    self.matches_ac(
                        &ac_match,
                        0,
                        &mut vec![false; subject_args.len()],
                        bindings,
                        depth + 1,
                    )
                } else {
                    self.matches_ordered(args, &subject_args, 0, 0, bindings, depth + 1)
                }
            }
            Pattern::Unsupported(construct) => {
                Err(MatchError::UnsupportedPattern(construct.clone()))
            }
            Pattern::SeqOne(_) | Pattern::SeqZero(_) | Pattern::Alt(_) => {
                unreachable!("extended patterns use the sequence matcher")
            }
        }
    }

    fn matches_ordered(
        &mut self,
        patterns: &[Pattern],
        subjects: &[Expr],
        pattern_index: usize,
        subject_index: usize,
        bindings: &mut Bindings,
        depth: usize,
    ) -> Result<bool, MatchError> {
        self.tick(depth)?;
        if pattern_index == patterns.len() {
            return Ok(subject_index == subjects.len());
        }
        let (pattern, default) = optional_parts(&patterns[pattern_index]);
        if subject_index < subjects.len() {
            let mut branch = bindings.clone();
            if self.matches(pattern, &subjects[subject_index], &mut branch, depth + 1)?
                && self.matches_ordered(
                    patterns,
                    subjects,
                    pattern_index + 1,
                    subject_index + 1,
                    &mut branch,
                    depth + 1,
                )?
            {
                *bindings = branch;
                return Ok(true);
            }
        } else if default.is_none() {
            return Ok(false);
        }
        if let Some(default) = default {
            let mut branch = bindings.clone();
            if self.matches(pattern, default, &mut branch, depth + 1)?
                && self.matches_ordered(
                    patterns,
                    subjects,
                    pattern_index + 1,
                    subject_index,
                    &mut branch,
                    depth + 1,
                )?
            {
                *bindings = branch;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn matches_ac(
        &mut self,
        ac_match: &AcMatch<'_>,
        pattern_index: usize,
        used: &mut [bool],
        bindings: &mut Bindings,
        depth: usize,
    ) -> Result<bool, MatchError> {
        self.tick(depth)?;
        if pattern_index == ac_match.patterns.len() {
            return Ok(used.iter().all(|is_used| *is_used));
        }
        let (pattern, default) = optional_parts(&ac_match.patterns[pattern_index]);
        let available = used
            .iter()
            .enumerate()
            .filter_map(|(index, is_used)| (!is_used).then_some(index))
            .collect::<Vec<_>>();
        let required_after = mandatory_ac_slots(&ac_match.patterns[pattern_index + 1..]);
        if available.len() < required_after + usize::from(default.is_none()) {
            return Ok(false);
        }

        // Try non-empty subsets in increasing size and canonical subject order,
        // preserving the old one-factor-first preference. Each candidate still
        // consumes matcher states through matches, so this remains bounded.
        let remaining_capacity = available.len() - required_after;
        let maximum_group_size = match ac_match.head {
            ExprHead::Add | ExprHead::Mul | ExprHead::Function(_) => remaining_capacity,
            ExprHead::Integer
            | ExprHead::Rational
            | ExprHead::Number
            | ExprHead::Symbol
            | ExprHead::Power => remaining_capacity.min(1),
        };
        for group_size in 1..=maximum_group_size {
            let mut selected = (0..group_size).collect::<Vec<_>>();
            loop {
                let selected_subjects = selected
                    .iter()
                    .map(|position| ac_match.subjects[available[*position]].clone())
                    .collect::<Vec<_>>();
                let grouped_expression = if group_size == 1 {
                    Some(selected_subjects[0].clone())
                } else {
                    combine_ac_arguments(ac_match.head, selected_subjects)
                };

                if let Some(grouped_expression) = grouped_expression {
                    let mut branch = bindings.clone();
                    if self.matches(pattern, &grouped_expression, &mut branch, depth + 1)? {
                        for position in &selected {
                            used[available[*position]] = true;
                        }
                        let matched = self.matches_ac(
                            ac_match,
                            pattern_index + 1,
                            used,
                            &mut branch,
                            depth + 1,
                        )?;
                        for position in &selected {
                            used[available[*position]] = false;
                        }
                        if matched {
                            *bindings = branch;
                            return Ok(true);
                        }
                    }
                }

                let mut next = group_size;
                while next > 0 {
                    let position = next - 1;
                    let maximum = available.len() - group_size + position;
                    if selected[position] != maximum {
                        break;
                    }
                    next -= 1;
                }
                if next == 0 {
                    break;
                }
                selected[next - 1] += 1;
                for position in next..group_size {
                    selected[position] = selected[position - 1] + 1;
                }
            }
        }
        if let Some(default) = default {
            let mut branch = bindings.clone();
            if self.matches(pattern, default, &mut branch, depth + 1)?
                && self.matches_ac(ac_match, pattern_index + 1, used, &mut branch, depth + 1)?
            {
                *bindings = branch;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn combine_ac_arguments(head: &ExprHead, arguments: Vec<Expr>) -> Option<Expr> {
    match head {
        ExprHead::Add => Some(Expr::add(arguments)),
        ExprHead::Mul => Some(Expr::mul(arguments)),
        ExprHead::Function(name) => Some(Expr::apply(name.clone(), arguments)),
        ExprHead::Integer
        | ExprHead::Rational
        | ExprHead::Number
        | ExprHead::Symbol
        | ExprHead::Power => None,
    }
}

fn optional_parts(pattern: &Pattern) -> (&Pattern, Option<&Expr>) {
    match pattern {
        Pattern::Optional { pattern, default } => (pattern, Some(default)),
        _ => (pattern, None),
    }
}

pub(crate) fn mandatory_ac_slots(patterns: &[Pattern]) -> usize {
    patterns
        .iter()
        .filter(|pattern| !matches!(pattern, Pattern::Optional { .. }))
        .count()
}

fn expression_head(expression: &Expr) -> ExprHead {
    match expression.view() {
        ExprView::Rational(_) => ExprHead::Rational,
        ExprView::Symbol(_) => ExprHead::Symbol,
        ExprView::Add(_) => ExprHead::Add,
        ExprView::Mul(_) => ExprHead::Mul,
        ExprView::Pow { .. } | ExprView::RationalPow { .. } => ExprHead::Power,
        ExprView::Function { function, .. } => ExprHead::Function(function.name().to_owned()),
    }
}

pub(crate) fn head_matches(expression: &Expr, expected: &ExprHead) -> bool {
    match expected {
        ExprHead::Integer => {
            matches!(expression.view(), ExprView::Rational(value) if value.denom().is_one())
        }
        ExprHead::Number => matches!(expression.view(), ExprView::Rational(_)),
        ExprHead::Power => match expression.view() {
            ExprView::Pow { .. } | ExprView::RationalPow { .. } => true,
            ExprView::Function { function, args } => function.name() == "Power" && args.len() == 2,
            _ => false,
        },
        _ => expression_head(expression) == *expected,
    }
}

pub(crate) fn arguments_for_head(
    expression: &Expr,
    expected_head: &ExprHead,
    attributes: &HeadAttributes,
) -> Option<Vec<Expr>> {
    // View unary exp(u) as the exact power E^u for power patterns only.
    if *expected_head == ExprHead::Power
        && let ExprView::Function { function, args } = expression.view()
        && function.name() == "exp"
        && args.len() == 1
    {
        return Some(vec![
            Expr::exact_constant(ExactConstant::EulerNumber),
            args[0].clone(),
        ]);
    }
    if head_matches(expression, expected_head) {
        return Some(match expression.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => Vec::new(),
            ExprView::Add(terms) | ExprView::Mul(terms) => terms.to_vec(),
            ExprView::Pow { base, exponent } => {
                vec![base.clone(), Expr::integer(exponent.clone())]
            }
            ExprView::RationalPow { base, exponent } => {
                vec![
                    base.clone(),
                    Expr::from_rational(exponent.clone())
                        .expect("a rational exponent is a valid rational expression"),
                ]
            }
            ExprView::Function { args, .. } => args.to_vec(),
        });
    }
    if attributes.associative {
        return Some(vec![expression.clone()]);
    }
    if !attributes.implicit_suffix.is_empty() {
        let mut args = vec![expression.clone()];
        args.extend(attributes.implicit_suffix.iter().cloned());
        return Some(args);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        AttributeMap, Bindings, ExprHead, HeadAttributes, MatchError, MatchLimits, Pattern,
        match_pattern, match_pattern_with_bindings,
    };
    use crate::Expr;

    fn algebraic_attributes() -> AttributeMap {
        AttributeMap::from([
            (
                ExprHead::Add,
                HeadAttributes {
                    associative: true,
                    commutative: true,
                    implicit_suffix: Vec::new(),
                },
            ),
            (
                ExprHead::Mul,
                HeadAttributes {
                    associative: true,
                    commutative: true,
                    implicit_suffix: Vec::new(),
                },
            ),
            (
                ExprHead::Power,
                HeadAttributes {
                    associative: false,
                    commutative: false,
                    implicit_suffix: vec![Expr::integer(1)],
                },
            ),
        ])
    }

    fn ac_attributes() -> AttributeMap {
        let mut attributes = AttributeMap::new();
        for head in [ExprHead::Add, ExprHead::Mul] {
            attributes.insert(
                head,
                HeadAttributes {
                    associative: true,
                    commutative: true,
                    implicit_suffix: Vec::new(),
                },
            );
        }
        attributes
    }

    fn blank() -> Pattern {
        Pattern::Blank { head: None }
    }

    fn capture(name: &str) -> Pattern {
        Pattern::Capture {
            name: name.to_owned(),
            pattern: Box::new(blank()),
        }
    }

    #[test]
    fn captures_are_consistent_and_typed() {
        let repeated = Pattern::Node {
            head: ExprHead::Function("f".to_owned()),
            args: vec![capture("x"), capture("x")],
        };
        assert!(
            match_pattern(
                &repeated,
                &Expr::apply("f", [Expr::integer(4), Expr::integer(4)]),
                &AttributeMap::new(),
                MatchLimits::default(),
            )
            .expect("valid pattern")
            .matched
        );
        assert!(
            !match_pattern(
                &repeated,
                &Expr::apply("f", [Expr::integer(4), Expr::integer(5)]),
                &AttributeMap::new(),
                MatchLimits::default(),
            )
            .expect("valid pattern")
            .matched
        );

        let symbol = Pattern::Blank {
            head: Some(ExprHead::Symbol),
        };
        assert!(
            !match_pattern(
                &symbol,
                &Expr::integer(4),
                &AttributeMap::new(),
                MatchLimits::default(),
            )
            .unwrap()
            .matched
        );

        let rational = Pattern::Blank {
            head: Some(ExprHead::Rational),
        };
        let integer = Pattern::Blank {
            head: Some(ExprHead::Integer),
        };
        let number = Pattern::Blank {
            head: Some(ExprHead::Number),
        };
        let integer_value = Expr::integer(4);
        let fraction = Expr::rational(3, 2).expect("nonzero denominator");
        assert!(
            match_pattern(
                &rational,
                &integer_value,
                &AttributeMap::new(),
                MatchLimits::default()
            )
            .unwrap()
            .matched
        );
        assert!(
            match_pattern(
                &integer,
                &integer_value,
                &AttributeMap::new(),
                MatchLimits::default()
            )
            .unwrap()
            .matched
        );
        assert!(
            !match_pattern(
                &integer,
                &fraction,
                &AttributeMap::new(),
                MatchLimits::default()
            )
            .unwrap()
            .matched
        );
        assert!(
            match_pattern(
                &number,
                &integer_value,
                &AttributeMap::new(),
                MatchLimits::default()
            )
            .unwrap()
            .matched
        );
        assert!(
            match_pattern(
                &number,
                &fraction,
                &AttributeMap::new(),
                MatchLimits::default()
            )
            .unwrap()
            .matched
        );
    }

    #[test]
    fn rational_power_matches_as_power_with_an_exact_rational_exponent() {
        let base = Expr::symbol("x");
        let exponent = Expr::rational(2, 3).expect("exact rational exponent");
        let powered = Expr::pow_rational(
            base.clone(),
            num_rational::BigRational::new(2.into(), 3.into()),
        )
        .expect("native rational power");
        let pattern = Pattern::Node {
            head: ExprHead::Power,
            args: vec![Pattern::Literal(base), Pattern::Literal(exponent)],
        };

        assert!(
            match_pattern(
                &pattern,
                &powered,
                &AttributeMap::new(),
                MatchLimits::default(),
            )
            .expect("valid power pattern")
            .matched
        );
    }

    #[test]
    fn symbolic_power_function_application_matches_power_pattern() {
        let base = Expr::symbol("x");
        let exponent = Expr::symbol("n");
        let pattern = Pattern::Node {
            head: ExprHead::Power,
            args: vec![capture("base"), capture("exponent")],
        };
        let attributes = AttributeMap::from([(
            ExprHead::Power,
            HeadAttributes {
                implicit_suffix: vec![Expr::integer(1)],
                ..HeadAttributes::default()
            },
        )]);
        let subject = Expr::apply("Power", [base.clone(), exponent.clone()]);

        let matched = match_pattern(&pattern, &subject, &attributes, MatchLimits::default())
            .expect("valid symbolic-power pattern");

        assert!(matched.matched);
        assert_eq!(matched.bindings["base"], base);
        assert_eq!(matched.bindings["exponent"], exponent);
    }

    #[test]
    fn optional_defaults_and_ac_matching_follow_declared_attributes() {
        let optional = Pattern::Node {
            head: ExprHead::Mul,
            args: vec![
                Pattern::Optional {
                    pattern: Box::new(capture("coefficient")),
                    default: Expr::integer(1),
                },
                capture("x"),
            ],
        };
        let attributes = ac_attributes();
        let matched = match_pattern(
            &optional,
            &Expr::symbol("x"),
            &attributes,
            MatchLimits::default(),
        )
        .unwrap();
        assert!(matched.matched);
        assert_eq!(matched.bindings["coefficient"], Expr::integer(1));
        assert_eq!(matched.bindings["x"], Expr::symbol("x"));

        let sum = Pattern::Node {
            head: ExprHead::Add,
            args: vec![capture("left"), capture("right")],
        };
        assert!(
            match_pattern(
                &sum,
                &Expr::add([Expr::symbol("y"), Expr::symbol("x")]),
                &attributes,
                MatchLimits::default(),
            )
            .unwrap()
            .matched
        );
    }

    #[test]
    fn ac_blank_captures_a_group_of_subject_operands() {
        let factor = Expr::symbol("x");
        let pattern = Pattern::Node {
            head: ExprHead::Mul,
            args: vec![capture("group"), Pattern::Literal(factor.clone())],
        };
        let grouped = Expr::mul([Expr::symbol("a"), Expr::symbol("b")]);
        let subject = Expr::mul([Expr::symbol("a"), Expr::symbol("b"), factor]);
        let matched = match_pattern(&pattern, &subject, &ac_attributes(), MatchLimits::default())
            .expect("valid AC grouped-blank pattern");

        assert!(matched.matched);
        assert_eq!(matched.bindings["group"], grouped);
    }

    #[test]
    fn ac_grouping_requires_both_attributes_and_respects_capture_type() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let c = Expr::symbol("c");
        let subject = Expr::mul([a.clone(), b.clone(), c.clone()]);
        let pattern = Pattern::Node {
            head: ExprHead::Mul,
            args: vec![capture("group"), Pattern::Literal(c.clone())],
        };
        let ac_match = match_pattern(&pattern, &subject, &ac_attributes(), MatchLimits::default())
            .expect("valid AC grouped-blank pattern");
        assert!(ac_match.matched);
        assert_eq!(ac_match.bindings["group"], Expr::mul([a, b]));

        for (associative, commutative) in [(true, false), (false, true), (false, false)] {
            let attributes = AttributeMap::from([(
                ExprHead::Mul,
                HeadAttributes {
                    associative,
                    commutative,
                    implicit_suffix: Vec::new(),
                },
            )]);
            let ordered = match_pattern(&pattern, &subject, &attributes, MatchLimits::default())
                .expect("valid non-AC grouped-blank pattern");
            assert!(
                !ordered.matched,
                "grouping occurred with attributes {associative}/{commutative}"
            );
        }

        let typed_pattern = Pattern::Node {
            head: ExprHead::Mul,
            args: vec![
                Pattern::Capture {
                    name: "symbol".to_owned(),
                    pattern: Box::new(Pattern::Blank {
                        head: Some(ExprHead::Symbol),
                    }),
                },
                Pattern::Literal(c),
            ],
        };
        let typed = match_pattern(
            &typed_pattern,
            &subject,
            &ac_attributes(),
            MatchLimits::default(),
        )
        .expect("valid typed AC pattern");
        assert!(!typed.matched, "typed Symbol capture absorbed a Mul group");
    }

    #[test]
    fn prebound_captures_use_repeated_capture_equality_without_mutation() {
        let pattern = capture("x");
        let initial = Bindings::from([("x".to_owned(), Expr::integer(4))]);
        let matched = match_pattern_with_bindings(
            &pattern,
            &Expr::integer(4),
            &initial,
            &AttributeMap::new(),
            MatchLimits::default(),
        )
        .expect("valid prebound capture");
        assert!(matched.matched);
        assert_eq!(matched.bindings, initial);
        assert_eq!(initial["x"], Expr::integer(4));

        let mismatch = match_pattern_with_bindings(
            &pattern,
            &Expr::integer(5),
            &initial,
            &AttributeMap::new(),
            MatchLimits::default(),
        )
        .expect("valid prebound capture with mismatch");
        assert!(!mismatch.matched);
        assert!(mismatch.bindings.is_empty());
        assert_eq!(initial["x"], Expr::integer(4));
    }

    #[test]
    fn matcher_reports_unsupported_patterns_and_exhausted_work() {
        let unsupported = Pattern::Unsupported("BlankSequence".to_owned());
        assert_eq!(
            match_pattern(
                &unsupported,
                &Expr::symbol("x"),
                &AttributeMap::new(),
                MatchLimits::default(),
            ),
            Err(MatchError::UnsupportedPattern("BlankSequence".to_owned()))
        );

        let difficult = Pattern::Node {
            head: ExprHead::Add,
            args: vec![capture("a"), capture("a"), capture("b")],
        };
        assert!(matches!(
            match_pattern(
                &difficult,
                &Expr::add([Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z")]),
                &ac_attributes(),
                MatchLimits {
                    max_states: 2,
                    max_depth: 256,
                },
            ),
            Err(MatchError::ResourceLimit {
                resource: "states",
                ..
            })
        ));
    }

    #[test]
    fn ac_search_reserves_subjects_for_required_slots() {
        let factors = (0..12)
            .map(|index| Expr::symbol(format!("x{index}")))
            .collect::<Vec<_>>();
        let subject = Expr::mul(factors);
        let impossible = Pattern::Node {
            head: ExprHead::Mul,
            args: vec![
                Pattern::Literal(subject.clone()),
                blank(),
                blank(),
                blank(),
                blank(),
            ],
        };
        let limits = MatchLimits {
            max_states: 8_000,
            max_depth: 32,
        };
        let rejected = match_pattern(&impossible, &subject, &ac_attributes(), limits)
            .expect("capacity pruning avoids exhausting the matcher budget");
        assert!(!rejected.matched);
        assert!(rejected.states < limits.max_states);

        let (x, y, z) = (Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z"));
        let positive = Pattern::Node {
            head: ExprHead::Mul,
            args: vec![
                Pattern::Literal(Expr::mul([x.clone(), y.clone()])),
                capture("rest"),
            ],
        };
        let matched = match_pattern(
            &positive,
            &Expr::mul([x, y, z.clone()]),
            &ac_attributes(),
            MatchLimits::default(),
        )
        .expect("feasible grouped match remains available");
        assert!(matched.matched);
        assert_eq!(matched.bindings["rest"], z);

        let optional = Pattern::Node {
            head: ExprHead::Mul,
            args: vec![
                Pattern::Literal(subject.clone()),
                Pattern::Optional {
                    pattern: Box::new(blank()),
                    default: Expr::integer(1),
                },
            ],
        };
        assert!(
            match_pattern(
                &optional,
                &subject,
                &ac_attributes(),
                MatchLimits::default()
            )
            .expect("optional default is not a mandatory subject slot")
            .matched
        );
    }

    #[test]
    fn optional_constructors_match_existing_optional_semantics() {
        assert_eq!(
            Pattern::opt_add_term("term"),
            Pattern::opt_wildcard("term", Expr::integer(0))
        );
        assert_eq!(
            Pattern::opt_mul_factor("factor"),
            Pattern::opt_wildcard("factor", Expr::integer(1))
        );
        assert_eq!(
            Pattern::opt_pow_exp("exponent"),
            Pattern::opt_wildcard("exponent", Expr::integer(1))
        );
    }

    #[test]
    fn optional_wildcards_use_additive_and_multiplicative_defaults() {
        let a = Expr::symbol("a");
        let x = Expr::symbol("x");
        let pattern = Pattern::Node {
            head: ExprHead::Add,
            args: vec![
                Pattern::Literal(a.clone()),
                Pattern::Node {
                    head: ExprHead::Mul,
                    args: vec![Pattern::opt_mul_factor("b"), Pattern::Literal(x.clone())],
                },
            ],
        };
        let attributes = algebraic_attributes();

        let omitted = match_pattern(
            &pattern,
            &Expr::add([a.clone(), x.clone()]),
            &attributes,
            MatchLimits::default(),
        )
        .expect("the optional product factor is defined");
        assert!(omitted.matched);
        assert_eq!(omitted.bindings["b"], Expr::integer(1));

        let explicit = match_pattern(
            &pattern,
            &Expr::add([a, Expr::mul([Expr::integer(3), x])]),
            &attributes,
            MatchLimits::default(),
        )
        .expect("the explicit product coefficient is defined");
        assert!(explicit.matched);
        assert_eq!(explicit.bindings["b"], Expr::integer(3));

        let term = Pattern::Node {
            head: ExprHead::Add,
            args: vec![
                Pattern::Literal(Expr::symbol("a")),
                Pattern::opt_add_term("term"),
            ],
        };
        let matched = match_pattern(
            &term,
            &Expr::symbol("a"),
            &attributes,
            MatchLimits::default(),
        )
        .expect("an omitted additive wildcard uses zero");
        assert!(matched.matched);
        assert_eq!(matched.bindings["term"], Expr::integer(0));
    }

    #[test]
    fn optional_power_wildcards_use_canonical_exponent_one() {
        let x = Expr::symbol("x");
        let pattern = Pattern::Node {
            head: ExprHead::Power,
            args: vec![Pattern::Literal(x.clone()), Pattern::opt_pow_exp("n_")],
        };
        let attributes = algebraic_attributes();

        let bare = match_pattern(&pattern, &x, &attributes, MatchLimits::default())
            .expect("the omitted exponent is canonical");
        assert!(bare.matched);
        assert_eq!(bare.bindings["n_"], Expr::integer(1));

        let squared = Expr::pow(x, 2).expect("positive integer power");
        let explicit = match_pattern(&pattern, &squared, &attributes, MatchLimits::default())
            .expect("the explicit exponent is ordered");
        assert!(explicit.matched);
        assert_eq!(explicit.bindings["n_"], Expr::integer(2));
    }
}
