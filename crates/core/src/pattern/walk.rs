use super::search::{Captures, Search};
use super::{Bindings, MatchError, MatchOptions, Pattern, PatternCondition};
use crate::{Expr, SymbolRegistry};
use std::{collections::BTreeSet, iter::FusedIterator};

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
            let (path, expression) = self.sites.as_mut()?.next()?;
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

/// Root-first occurrence traversal shared by matching and simultaneous rewriting.
pub(crate) struct Sites<'a> {
    pending: Vec<(Vec<usize>, &'a Expr)>,
    current: Option<(Vec<usize>, &'a Expr)>,
    min_level: usize,
    max_level: Option<usize>,
}

impl<'a> Sites<'a> {
    pub(crate) fn new(expression: &'a Expr, options: &MatchOptions) -> Self {
        Self {
            pending: vec![(Vec::new(), expression)],
            current: None,
            min_level: options.min_level,
            max_level: options.max_level,
        }
    }

    pub(crate) fn next(&mut self) -> Option<(&[usize], &'a Expr)> {
        if let Some((path, site)) = self.current.take() {
            self.descend(&path, site);
        }
        while let Some((path, site)) = self.pending.pop() {
            if path.len() < self.min_level {
                self.descend(&path, site);
                continue;
            }
            let (path, site) = self.current.insert((path, site));
            return Some((path, *site));
        }
        None
    }

    pub(crate) fn prune(&mut self) {
        self.current = None;
    }

    fn descend(&mut self, path: &[usize], site: &'a Expr) {
        if self.max_level.is_none_or(|max| path.len() < max) {
            self.pending
                .extend(site.children().iter().enumerate().rev().map(|(i, child)| {
                    let mut path = path.to_vec();
                    path.push(i);
                    (path, child)
                }));
        }
    }
}
