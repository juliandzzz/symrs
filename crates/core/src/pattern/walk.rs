use super::search::{Captures, Search};
use super::{Bindings, MatchError, MatchOptions, Pattern, PatternCondition};
use crate::{Expr, SymbolRegistry};
use std::{
    collections::{BTreeSet, HashSet},
    iter::FusedIterator,
};

/// One occurrence and assignment found by the matcher.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocatedMatch {
    expression: Expr,
    path: Vec<usize>,
    captures: Captures,
}

impl LocatedMatch {
    /// The matched expression, including its domain conditions.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }
    /// The zero-based indices into [`Expr::children`]; empty at the root.
    pub fn path(&self) -> &[usize] {
        &self.path
    }
    /// Compatibility view: sequence captures appear as `Sequence(...)`.
    /// Use [`Self::scalar`] and [`Self::sequence`] to distinguish capture kinds.
    pub fn bindings(&self) -> Bindings {
        self.captures.values()
    }
    /// Value captured by a scalar wildcard, if any.
    pub fn scalar(&self, name: &str) -> Option<&Expr> {
        self.captures.scalar(name)
    }
    /// Values captured by a sequence wildcard, in matched order.
    pub fn sequence(&self, name: &str) -> Option<&[Expr]> {
        self.captures.sequence(name)
    }
    /// Product of the parities of the antisymmetric argument permutations.
    pub fn sign(&self) -> i8 {
        self.captures.sign()
    }

    pub(crate) fn at_path(mut self, path: &[usize]) -> Self {
        self.path.extend_from_slice(path);
        self
    }
}

/// Iterator over matches at value occurrences.
pub struct MatchIter<'a> {
    pattern: &'a Pattern,
    registry: &'a SymbolRegistry,
    options: &'a MatchOptions,
    condition: Option<&'a PatternCondition>,
    sites: Option<Sites<'a>>,
    matches: std::vec::IntoIter<LocatedMatch>,
}

/// Match one site, stopping at the first assignment that satisfies `condition`.
/// Traversal levels in `options` do not apply to a single site.
pub fn match_at_site(
    pattern: &Pattern,
    expression: &Expr,
    registry: &SymbolRegistry,
    options: &MatchOptions,
    condition: Option<&PatternCondition>,
) -> Result<Option<LocatedMatch>, MatchError> {
    let mut matched = None;
    let mut seen = BTreeSet::new();
    Search::new(registry, options).run(pattern, expression, &mut |captures| {
        if condition.is_some_and(|c| {
            !seen.insert(captures.clone()) || !c.accepts(expression, &captures, registry)
        }) {
            return false;
        }
        matched = Some(LocatedMatch {
            expression: expression.clone(),
            path: Vec::new(),
            captures,
        });
        true
    })?;
    Ok(matched)
}

/// Search value occurrences in depth-first, root-first child order.
///
/// A match is distinct by occurrence, capture values and kinds, and sign.
/// Sequences try longer captures first unless named in `options.non_greedy`;
/// unordered heads preserve relative order within each selected sequence.
/// An odd permutation of a nested antisymmetric node is permitted only
/// where the outer head can factor out a sign (multiplication or `Linear`).
/// The search buffers only the matches for the current site. Exhausting the
/// budget at a site ends the iterator with one error.
pub fn match_all_iter<'a>(
    pattern: &'a Pattern,
    expression: &'a Expr,
    registry: &'a SymbolRegistry,
    options: &'a MatchOptions,
    condition: Option<&'a PatternCondition>,
) -> MatchIter<'a> {
    MatchIter {
        pattern,
        registry,
        options,
        condition,
        sites: Some(Sites::new(expression, options)),
        matches: Vec::new().into_iter(),
    }
}

/// Collect all distinct matches in the order of [`match_all_iter`].
pub fn find_all_matches(
    pattern: &Pattern,
    expression: &Expr,
    registry: &SymbolRegistry,
    options: &MatchOptions,
    condition: Option<&PatternCondition>,
) -> Result<Vec<LocatedMatch>, MatchError> {
    match_all_iter(pattern, expression, registry, options, condition).collect()
}

impl Iterator for MatchIter<'_> {
    type Item = Result<LocatedMatch, MatchError>;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(matched) = self.matches.next() {
                return Some(Ok(matched));
            }
            let sites = self.sites.as_mut()?;
            let (path, expression) = sites.next()?;
            let mut seen = BTreeSet::new();
            let mut matches = Vec::new();
            let result = Search::new(self.registry, self.options).run(
                self.pattern,
                expression,
                &mut |captures| {
                    if seen.insert(captures.clone())
                        && self
                            .condition
                            .is_none_or(|c| c.accepts(expression, &captures, self.registry))
                    {
                        matches.push(LocatedMatch {
                            expression: expression.clone(),
                            path: path.to_vec(),
                            captures,
                        });
                    }
                    false
                },
            );
            if let Err(err) = result {
                self.sites = None;
                return Some(Err(err));
            }
            if !matches.is_empty() {
                sites.record_match();
            }
            self.matches = matches.into_iter();
        }
    }
}

impl FusedIterator for MatchIter<'_> {}

pub(crate) fn has_match(
    pattern: &Pattern,
    expression: &Expr,
    registry: &SymbolRegistry,
    options: &MatchOptions,
    condition: Option<&PatternCondition>,
) -> Result<bool, MatchError> {
    let mut sites = Sites::new(expression, options);
    while let Some((_, expression)) = sites.next() {
        if match_at_site(pattern, expression, registry, options, condition)?.is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

impl MatchOptions {
    // Above the minimum, unbounded searches have the same residual level policy.
    pub(crate) fn site_key(&self, site: &Expr, level: usize) -> (usize, usize) {
        let level = if self.max_level.is_some() {
            level
        } else {
            level.min(self.min_level)
        };
        (site.value_node_id(), level)
    }
}

/// A successful subtree must be replayed at every occurrence, with a new path.
/// Only a completed subtree with no matches can be skipped unconditionally.
pub(crate) struct Sites<'a> {
    stack: Vec<Frame<'a>>,
    path: Vec<usize>,
    misses: HashSet<(usize, usize)>,
    options: &'a MatchOptions,
}

struct Frame<'a> {
    site: &'a Expr,
    next_child: Option<usize>,
    matched: bool,
}

impl<'a> Sites<'a> {
    pub(crate) fn new(expression: &'a Expr, options: &'a MatchOptions) -> Self {
        Self {
            stack: vec![Frame {
                site: expression,
                next_child: None,
                matched: false,
            }],
            path: Vec::new(),
            misses: HashSet::new(),
            options,
        }
    }

    fn record_match(&mut self) {
        self.stack.last_mut().expect("visited site").matched = true;
    }

    pub(crate) fn next(&mut self) -> Option<(&[usize], &'a Expr)> {
        while let Some(frame) = self.stack.last_mut() {
            let level = self.path.len();
            let site = frame.site;
            let index = match frame.next_child {
                Some(index) => index,
                None if level >= self.options.min_level => {
                    frame.next_child = Some(0);
                    return Some((&self.path, site));
                }
                None => 0,
            };
            if self.options.max_level.is_none_or(|max| level < max)
                && let Some(child) = site.children().get(index)
            {
                frame.next_child = Some(index + 1);
                if !self
                    .misses
                    .contains(&self.options.site_key(child, level + 1))
                {
                    self.path.push(index);
                    self.stack.push(Frame {
                        site: child,
                        next_child: None,
                        matched: false,
                    });
                }
                continue;
            }
            let matched = frame.matched;
            self.stack.pop();
            self.path.pop();
            if !matched {
                self.misses.insert(self.options.site_key(site, level));
            } else if let Some(parent) = self.stack.last_mut() {
                parent.matched = true;
            }
        }
        None
    }
}
