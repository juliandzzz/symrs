//! Backtracking search for scalar and sequence matches under declared head symmetries.

use std::collections::{BTreeMap, BTreeSet};

use crate::attributes::{SymbolAttribute, SymbolRegistry};
use crate::{Expr, ExprView};

use super::{
    AttributeMap, Bindings, ExprHead, HeadAttributes, MatchError, MatchOptions, Pattern,
    arguments_for_head, head_matches,
};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Captures {
    entries: BTreeMap<String, Captured>,
    sign: i8,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Captured {
    Scalar(Expr),
    Sequence(Vec<Expr>),
}

impl Captures {
    pub(super) fn values(&self) -> Bindings {
        self.entries
            .iter()
            .map(|(name, value)| {
                let expr = match value {
                    Captured::Scalar(value) => value.clone(),
                    Captured::Sequence(values) => Expr::apply("Sequence", values.iter().cloned()),
                };
                (name.clone(), expr)
            })
            .collect()
    }

    pub(super) fn sign(&self) -> i8 {
        self.sign
    }

    pub(super) fn scalar(&self, name: &str) -> Option<&Expr> {
        match self.entries.get(name)? {
            Captured::Scalar(value) => Some(value),
            Captured::Sequence(_) => None,
        }
    }

    pub(super) fn sequence(&self, name: &str) -> Option<&[Expr]> {
        match self.entries.get(name)? {
            Captured::Sequence(values) => Some(values),
            Captured::Scalar(_) => None,
        }
    }

    fn new(values: Bindings) -> Self {
        Self {
            entries: values
                .into_iter()
                .map(|(name, expr)| (name, Captured::Scalar(expr)))
                .collect(),
            sign: 1,
        }
    }

    fn bind(&mut self, name: &str, value: &Expr, search: &Search<'_>) -> bool {
        if self.entries.contains_key(name) {
            return self
                .scalar(name)
                .is_some_and(|previous| search.same(previous, value));
        }
        self.entries
            .insert(name.to_owned(), Captured::Scalar(value.clone()));
        true
    }

    fn bind_sequence(&mut self, name: &str, values: Vec<Expr>, search: &Search<'_>) -> bool {
        if self.entries.contains_key(name) {
            return self.sequence(name).is_some_and(|previous| {
                previous.len() == values.len()
                    && previous.iter().zip(values).all(|(a, b)| search.same(a, &b))
            });
        }
        self.entries
            .insert(name.to_owned(), Captured::Sequence(values));
        true
    }
}

pub(crate) type Equivalence<'a> = &'a dyn Fn(&Expr, &Expr) -> bool;

pub(crate) fn search_with_attributes(
    pattern: &Pattern,
    expression: &Expr,
    attributes: &AttributeMap,
    limits: super::MatchLimits,
    initial: &Bindings,
    equivalent: Option<Equivalence<'_>>,
    visitor: &mut dyn FnMut(Bindings, usize) -> bool,
) -> Result<usize, MatchError> {
    let registry = SymbolRegistry::default();
    let options = MatchOptions {
        limits,
        ..MatchOptions::default()
    };
    let mut search = Search::new(&registry, &options).with_head_attributes(attributes, equivalent);
    let mut seen = BTreeSet::new();
    search.matches(
        pattern,
        expression,
        Captures::new(initial.clone()),
        0,
        &mut |search, captures| {
            let values = captures.values();
            Ok(seen.insert(values.clone()) && visitor(values, search.states))
        },
    )?;
    Ok(search.states)
}

pub(super) struct Search<'a> {
    registry: &'a SymbolRegistry,
    options: &'a MatchOptions,
    head_attributes: Option<&'a AttributeMap>,
    equivalent: Option<Equivalence<'a>>,
    states: usize,
}

impl<'a> Search<'a> {
    pub(super) fn new(registry: &'a SymbolRegistry, options: &'a MatchOptions) -> Self {
        Self {
            registry,
            options,
            head_attributes: None,
            equivalent: None,
            states: 0,
        }
    }

    pub(super) fn run(
        &mut self,
        pattern: &Pattern,
        expression: &Expr,
        visitor: &mut dyn FnMut(Captures) -> bool,
    ) -> Result<(), MatchError> {
        self.matches(
            pattern,
            expression,
            Captures::new(Bindings::new()),
            0,
            &mut |_, captures| Ok(visitor(captures)),
        )?;
        Ok(())
    }

    fn with_head_attributes(
        mut self,
        attributes: &'a AttributeMap,
        equivalent: Option<Equivalence<'a>>,
    ) -> Self {
        self.head_attributes = Some(attributes);
        self.equivalent = equivalent;
        self
    }

    fn matches(
        &mut self,
        pattern: &Pattern,
        expression: &Expr,
        captures: Captures,
        depth: usize,
        visitor: &mut Visitor<'a, '_>,
    ) -> Step {
        self.tick(depth)?;
        match pattern {
            Pattern::Literal(value) if self.same(value, expression) => visitor(self, captures),
            Pattern::Blank { head }
                if head
                    .as_ref()
                    .is_none_or(|h| self.matches_head(expression, h)) =>
            {
                visitor(self, captures)
            }
            Pattern::Literal(_) | Pattern::Blank { .. } => Ok(false),
            Pattern::Capture { name, pattern } => {
                let sign = captures.sign;
                self.matches(
                    pattern,
                    expression,
                    captures,
                    depth + 1,
                    &mut |search, mut branch| {
                        let oriented = if branch.sign == sign {
                            expression.clone()
                        } else {
                            Expr::mul([Expr::integer(-1), expression.clone()])
                        };
                        if branch.bind(name, &oriented, search) {
                            visitor(search, branch)
                        } else {
                            Ok(false)
                        }
                    },
                )
            }
            Pattern::Optional { pattern, .. } => {
                self.matches(pattern, expression, captures, depth + 1, visitor)
            }
            Pattern::Node { head, args } => {
                self.node(head, args, expression, captures, depth + 1, visitor)
            }
            Pattern::Alt(choices) => {
                for choice in choices {
                    if self.matches(choice, expression, captures.clone(), depth + 1, visitor)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Pattern::SeqOne(_) | Pattern::SeqZero(_) => Err(MatchError::UnsupportedPattern(
                "sequence wildcard outside argument list".into(),
            )),
            Pattern::Unsupported(construct) => {
                Err(MatchError::UnsupportedPattern(construct.clone()))
            }
        }
    }

    fn node(
        &mut self,
        head: &ExprHead,
        patterns: &[Pattern],
        expression: &Expr,
        captures: Captures,
        depth: usize,
        visitor: &mut Visitor<'a, '_>,
    ) -> Step {
        let head_attrs = self.head_attributes.and_then(|map| map.get(head));
        let mut mode = ArgumentMode {
            head,
            grouped: false,
            unordered: false,
            signed: false,
            linear: false,
        };
        let attributes = if let ExprHead::Function(name) = head {
            self.registry.attributes(name)
        } else {
            Default::default()
        };
        mode.signed = attributes.contains(SymbolAttribute::Antisymmetric);
        mode.linear = *head == ExprHead::Mul || attributes.contains(SymbolAttribute::Linear);
        mode.unordered = mode.signed || attributes.contains(SymbolAttribute::Symmetric);
        let mut subjects = if let Some(head_attrs) = head_attrs {
            mode.grouped = head_attrs.associative && head_attrs.commutative;
            mode.unordered |= head_attrs.commutative;
            arguments_for_head(expression, head, head_attrs)
        } else if self.head_attributes.is_none() && matches!(head, ExprHead::Add | ExprHead::Mul) {
            mode.grouped = true;
            mode.unordered = true;
            let identity = Expr::integer(i32::from(*head == ExprHead::Mul));
            if expression.as_rational() == identity.as_rational() {
                Some(Vec::new())
            } else {
                arguments_for_head(
                    expression,
                    head,
                    &HeadAttributes {
                        associative: true,
                        ..HeadAttributes::default()
                    },
                )
            }
        } else if let (ExprHead::Function(name), ExprView::Function { function, args }) =
            (head, expression.view())
        {
            if !self.same_name(function.name(), name) {
                return Ok(false);
            }
            Some(if attributes.contains(SymbolAttribute::Flat) {
                self.flatten(name, args, depth)?
            } else {
                args.to_vec()
            })
        } else {
            arguments_for_head(expression, head, &HeadAttributes::default())
        };
        let Some(subjects) = &mut subjects else {
            return Ok(false);
        };
        if mode.signed {
            let values: Vec<_> = subjects
                .iter()
                .map(Expr::strip_conditions_for_algebraic)
                .collect();
            if values
                .iter()
                .enumerate()
                .any(|(i, a)| values[..i].iter().any(|b| self.same(a, b)))
            {
                return Ok(false);
            }
        }
        let rotations = if !mode.unordered && attributes.contains(SymbolAttribute::Cyclesymmetric) {
            subjects.len().max(1)
        } else {
            1
        };
        for rotation in 0..rotations {
            if rotation > 0 {
                subjects.rotate_left(1);
            }
            if self.arguments(
                ArgumentList {
                    tail: patterns,
                    subjects,
                    mode,
                },
                captures.clone(),
                depth,
                visitor,
            )? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn flatten(
        &mut self,
        name: &str,
        args: &[Expr],
        depth: usize,
    ) -> Result<Vec<Expr>, MatchError> {
        let mut flat = Vec::new();
        // Keep only a cursor per active level, even for very wide nodes.
        let mut stack = vec![args.iter()];
        while let Some(children) = stack.last_mut() {
            let Some(expr) = children.next() else {
                stack.pop();
                continue;
            };
            self.tick(depth + stack.len() - 1)?;
            match expr.view() {
                ExprView::Function { function, args } if self.same_name(name, function.name()) => {
                    stack.push(args.iter());
                }
                _ => flat.push(expr.clone()),
            }
        }
        Ok(flat)
    }

    fn arguments(
        &mut self,
        list: ArgumentList<'_>,
        captures: Captures,
        depth: usize,
        visitor: &mut Visitor<'a, '_>,
    ) -> Step {
        self.tick(depth)?;
        let Some((pattern, tail)) = list.tail.split_first() else {
            return if list.subjects.is_empty() {
                visitor(self, captures)
            } else {
                Ok(false)
            };
        };
        self.slot(
            pattern,
            ArgumentList { tail, ..list },
            captures,
            depth + 1,
            visitor,
        )
    }

    fn slot(
        &mut self,
        pattern: &Pattern,
        list: ArgumentList<'_>,
        captures: Captures,
        depth: usize,
        visitor: &mut Visitor<'a, '_>,
    ) -> Step {
        self.tick(depth)?;
        if let Pattern::Alt(choices) = pattern {
            for choice in choices {
                if self.slot(choice, list, captures.clone(), depth + 1, visitor)? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        let required = list.tail.iter().map(minimum_slots).sum::<usize>();
        let Some(capacity) = list.subjects.len().checked_sub(required) else {
            return Ok(false);
        };
        let (pattern, default) = match pattern {
            Pattern::Optional { pattern, default } => (pattern.as_ref(), Some(default)),
            _ => (pattern, None),
        };
        let sequence = match pattern {
            Pattern::SeqOne(name) => Some((name, 1)),
            Pattern::SeqZero(name) => Some((name, 0)),
            _ => None,
        };
        let (min, max, greedy) = if let Some((name, minimum)) = sequence {
            (minimum, capacity, !self.options.non_greedy.contains(name))
        } else {
            let grouped = list.mode.grouped
                && matches!(
                    list.mode.head,
                    ExprHead::Add | ExprHead::Mul | ExprHead::Function(_)
                );
            (1, if grouped { capacity } else { capacity.min(1) }, false)
        };
        // The last slot must consume all remaining arguments.
        let min = if list.tail.is_empty() {
            min.max(list.subjects.len())
        } else {
            min
        };
        for size in min..=max {
            let size = if greedy { max - (size - min) } else { size };
            for positions in Selections::new(list.subjects.len(), size, list.mode.unordered) {
                self.tick(depth)?;
                let mut branch = captures.clone();
                if list.mode.signed
                    && positions
                        .iter()
                        .enumerate()
                        .fold(false, |odd, (i, p)| odd ^ ((p - i) % 2 == 1))
                {
                    branch.sign = -branch.sign;
                }
                let (selected, rest) = partition(list.subjects, &positions);
                let remaining = list.after(&rest);
                let stop = if let Some((name, _)) = sequence {
                    branch.bind_sequence(name, selected, self)
                        && self.arguments(remaining, branch, depth + 1, visitor)?
                } else {
                    let value = match selected.len() {
                        1 => selected.into_iter().next().unwrap(),
                        _ => super::combine_ac_arguments(list.mode.head, selected)
                            .expect("groupable head"),
                    };
                    let sign = branch.sign;
                    self.matches(pattern, &value, branch, depth + 1, &mut |search, branch| {
                        if !list.mode.linear && branch.sign != sign {
                            return Ok(false);
                        }
                        search.arguments(remaining, branch, depth + 1, visitor)
                    })?
                };
                if stop {
                    return Ok(true);
                }
            }
        }
        if let Some(default) = default
            && (!list.tail.is_empty() || list.subjects.is_empty())
        {
            let sign = captures.sign;
            return self.matches(
                pattern,
                default,
                captures,
                depth + 1,
                &mut |search, branch| {
                    if !list.mode.linear && branch.sign != sign {
                        return Ok(false);
                    }
                    search.arguments(list, branch, depth + 1, visitor)
                },
            );
        }
        Ok(false)
    }

    fn tick(&mut self, depth: usize) -> Result<(), MatchError> {
        let limits = self.options.limits;
        if depth > limits.max_depth {
            return Err(MatchError::ResourceLimit {
                resource: "depth",
                limit: limits.max_depth,
            });
        }
        if self.states == limits.max_states {
            return Err(MatchError::ResourceLimit {
                resource: "states",
                limit: limits.max_states,
            });
        }
        self.states += 1;
        Ok(())
    }

    fn same(&self, left: &Expr, right: &Expr) -> bool {
        if let Some(equivalent) = self.equivalent {
            return equivalent(left, right);
        }
        left == right
            || match (left.view(), right.view()) {
                (ExprView::Symbol(a), ExprView::Symbol(b)) => {
                    self.same_name(a.name(), b.name())
                        && left.domain_conditions() == right.domain_conditions()
                }
                (
                    ExprView::Function {
                        function: a,
                        args: aa,
                    },
                    ExprView::Function {
                        function: b,
                        args: ba,
                    },
                ) => {
                    self.same_name(a.name(), b.name())
                        && aa.len() == ba.len()
                        && left.domain_conditions() == right.domain_conditions()
                        && aa.iter().zip(ba).all(|(a, b)| self.same(a, b))
                }
                _ => false,
            }
    }

    fn same_name(&self, a: &str, b: &str) -> bool {
        a == b || self.registry.canonical_name(a) == self.registry.canonical_name(b)
    }

    fn matches_head(&self, expression: &Expr, head: &ExprHead) -> bool {
        if let (ExprHead::Function(expected), ExprView::Function { function, .. }) =
            (head, expression.view())
        {
            return self.same_name(function.name(), expected);
        }
        head_matches(expression, head)
    }
}

#[derive(Clone, Copy)]
struct ArgumentMode<'a> {
    head: &'a ExprHead,
    unordered: bool,
    grouped: bool,
    signed: bool,
    linear: bool,
}

#[derive(Clone, Copy)]
struct ArgumentList<'a> {
    tail: &'a [Pattern],
    subjects: &'a [Expr],
    mode: ArgumentMode<'a>,
}

impl ArgumentList<'_> {
    fn after<'a>(&'a self, subjects: &'a [Expr]) -> ArgumentList<'a> {
        ArgumentList { subjects, ..*self }
    }
}

type Step = Result<bool, MatchError>;
type Visitor<'a, 'v> = dyn FnMut(&mut Search<'a>, Captures) -> Step + 'v;

fn minimum_slots(pattern: &Pattern) -> usize {
    let mut pending = Vec::new();
    let mut current = pattern;
    loop {
        match current {
            Pattern::SeqZero(_) | Pattern::Optional { .. } => return 0,
            Pattern::Alt(choices) => pending.extend(choices),
            _ => {}
        }
        let Some(next) = pending.pop() else {
            return 1;
        };
        current = next;
    }
}

fn partition(subjects: &[Expr], indices: &[usize]) -> (Vec<Expr>, Vec<Expr>) {
    let mut selected = Vec::with_capacity(indices.len());
    let mut rest = Vec::with_capacity(subjects.len() - indices.len());
    let mut positions = indices.iter().copied().peekable();
    for (i, expr) in subjects.iter().enumerate() {
        if positions.next_if_eq(&i).is_some() {
            selected.push(expr.clone());
        } else {
            rest.push(expr.clone());
        }
    }
    (selected, rest)
}

struct Selections {
    current: Option<Vec<usize>>,
    width: usize,
    unordered: bool,
}

impl Selections {
    fn new(width: usize, size: usize, unordered: bool) -> Self {
        Self {
            current: Some((0..size).collect()),
            width,
            unordered,
        }
    }
}

impl Iterator for Selections {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        let current = self.current.take()?;
        if self.unordered {
            let size = current.len();
            if let Some(i) = (0..size)
                .rev()
                .find(|&i| current[i] < self.width - size + i)
            {
                let mut next = current[..i].to_vec();
                next.extend(current[i] + 1..current[i] + 1 + size - i);
                self.current = Some(next);
            }
        }
        Some(current)
    }
}
