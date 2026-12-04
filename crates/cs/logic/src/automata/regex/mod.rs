//! Exact derivatives of extended regular expressions over Rust `char` values.
//!
//! The universe is all finite words of Unicode scalar values, including the
//! empty word. Matching tests the whole word without Unicode normalization
//! or grapheme segmentation. Methods suffixed `_on` restrict the result to
//! words over the supplied alphabet.

use std::sync::Arc;

use crate::{Budget, LogicError, LogicLimits};

use engine::{Engine, Id, Kind, Node, Op};

pub use automaton::Dfa;

mod automaton;
mod engine;

/// An immutable regular expression with union, intersection and complement.
#[derive(Clone, Debug)]
pub struct Regex {
    nodes: Arc<[Node]>,
}

/// The normalized syntactic form of an expression or subexpression.
/// Boolean operands are unordered; concatenation operands retain their order.
#[derive(Clone, Debug)]
pub enum RegexKind<'a> {
    Empty,
    Epsilon,
    Char(char),
    Concat(RegexOperands<'a>),
    Union(RegexOperands<'a>),
    Star(RegexView<'a>),
    Inter(RegexOperands<'a>),
    Complement(RegexView<'a>),
    /// The normalized form of the complement of the empty language.
    Universal,
}

/// A borrowed view of a regular expression's subexpression.
#[derive(Clone, Copy, Debug)]
pub struct RegexView<'a> {
    nodes: &'a [Node],
    root: Id,
}

/// An iterator over the operands of a normalized n-ary expression.
#[derive(Clone, Debug)]
pub struct RegexOperands<'a> {
    nodes: &'a [Node],
    ids: std::slice::Iter<'a, Id>,
}

impl Regex {
    /// The empty language, which accepts no words.
    pub fn empty() -> Self {
        Self::atom(Kind::Empty)
    }

    /// The language consisting of the empty word alone.
    pub fn epsilon() -> Self {
        Self::atom(Kind::Epsilon)
    }

    /// The language consisting of a single one-character word.
    pub fn literal(ch: char) -> Self {
        Self::atom(Kind::Literal(ch))
    }

    /// The language of all words, including the empty word.
    pub fn universal() -> Self {
        Self::atom(Kind::Universal)
    }

    /// Concatenates the expressions in order. With no operands, returns epsilon.
    pub fn concat(parts: &[Self], limits: &LogicLimits) -> Result<Self, LogicError> {
        Self::combine(Op::Concat, parts, limits)
    }

    /// Takes the union of the languages. With no operands, returns the empty language.
    pub fn union(parts: &[Self], limits: &LogicLimits) -> Result<Self, LogicError> {
        Self::combine(Op::Union, parts, limits)
    }

    /// Takes the intersection of the languages. With no operands, returns the universal language.
    pub fn intersection(parts: &[Self], limits: &LogicLimits) -> Result<Self, LogicError> {
        Self::combine(Op::Intersection, parts, limits)
    }

    /// Repeats this language zero or more times (Kleene star).
    pub fn star(&self, limits: &LogicLimits) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let mut engine = Engine::default();
        let root = engine.import(&self.nodes, &mut budget)?;
        let result = engine.star(root, &mut budget)?;
        engine
            .export(result, &mut budget)
            .map(|nodes| Self { nodes })
    }

    /// Takes the complement with respect to all finite words of Unicode scalar values.
    pub fn complement(&self, limits: &LogicLimits) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let mut engine = Engine::default();
        let root = engine.import(&self.nodes, &mut budget)?;
        let result = engine.complement(root, &mut budget)?;
        engine
            .export(result, &mut budget)
            .map(|nodes| Self { nodes })
    }

    /// Tests whether the language contains the empty word.
    pub fn nullable(&self) -> bool {
        self.nodes[self.nodes.len() - 1].nullable
    }

    /// Borrows the normalized root and exposes its operands without copying the DAG.
    pub fn kind(&self) -> RegexKind<'_> {
        RegexView {
            nodes: &self.nodes,
            root: self.nodes.len() - 1,
        }
        .kind()
    }

    /// Returns the left quotient by `ch`: the language of `w` for which `ch w` matches.
    pub fn derivative(&self, ch: char, limits: &LogicLimits) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let mut engine = Engine::default();
        let root = engine.import(&self.nodes, &mut budget)?;
        let derivative = engine.derive(root, ch, &mut budget)?;
        engine
            .export(derivative, &mut budget)
            .map(|nodes| Self { nodes })
    }

    /// Tests whole-word acceptance.
    pub fn is_match(&self, word: &str, limits: &LogicLimits) -> Result<bool, LogicError> {
        let mut budget = Budget::new(limits);
        let mut engine = Engine::default();
        let mut state = engine.import(&self.nodes, &mut budget)?;
        for ch in word.chars() {
            state = engine.derive(state, ch, &mut budget)?;
        }
        Ok(engine.nullable(state))
    }

    /// Builds the reachable derivative DFA over all Unicode scalar values.
    pub fn to_dfa(&self, limits: &LogicLimits) -> Result<Dfa, LogicError> {
        self.build_dfa(None, limits)
    }

    /// Builds the reachable derivative DFA restricted to the given alphabet.
    ///
    /// Alphabet order and duplicates are ignored. Missing literals are permitted.
    /// Every word with a character outside this alphabet is rejected, even under
    /// complement. The empty alphabet permits just the empty word.
    pub fn to_dfa_on(&self, alphabet: &[char], limits: &LogicLimits) -> Result<Dfa, LogicError> {
        self.build_dfa(Some(alphabet), limits)
    }

    /// Returns the shortest word accepted by exactly one expression, or `None` if
    /// they are equivalent over all Unicode scalar values.
    ///
    /// Length is measured in Unicode scalar values; ties use lexicographic `char`
    /// order. Exhausting limits returns an error, not an equivalence answer.
    pub fn counterexample(
        &self,
        other: &Self,
        limits: &LogicLimits,
    ) -> Result<Option<String>, LogicError> {
        self.compare(other, None, limits)
    }

    /// Like [`Self::counterexample`], but quantifies only over words using the
    /// supplied alphabet, including the empty word.
    pub fn counterexample_on(
        &self,
        other: &Self,
        alphabet: &[char],
        limits: &LogicLimits,
    ) -> Result<Option<String>, LogicError> {
        self.compare(other, Some(alphabet), limits)
    }

    fn build_dfa(
        &self,
        alphabet: Option<&[char]>,
        limits: &LogicLimits,
    ) -> Result<Dfa, LogicError> {
        let mut budget = Budget::new(limits);
        let mut engine = Engine::default();
        let root = engine.import(&self.nodes, &mut budget)?;
        automaton::build(engine, root, alphabet, &mut budget)
    }

    fn compare(
        &self,
        other: &Self,
        alphabet: Option<&[char]>,
        limits: &LogicLimits,
    ) -> Result<Option<String>, LogicError> {
        let mut budget = Budget::new(limits);
        let mut engine = Engine::default();
        let roots = (
            engine.import(&self.nodes, &mut budget)?,
            engine.import(&other.nodes, &mut budget)?,
        );
        automaton::counterexample(engine, roots, alphabet, &mut budget)
    }

    fn atom(kind: Kind) -> Self {
        Self {
            nodes: Arc::new([Node::new(kind, &[])]),
        }
    }

    fn combine(op: Op, parts: &[Self], limits: &LogicLimits) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let mut engine = Engine::default();
        let mut roots = Vec::new();
        for part in parts {
            budget.nodes(roots.len() + 1)?;
            roots.push(engine.import(&part.nodes, &mut budget)?);
        }
        let result = engine.combine(op, roots, &mut budget)?;
        engine
            .export(result, &mut budget)
            .map(|nodes| Self { nodes })
    }
}

impl<'a> RegexView<'a> {
    /// Borrows the normalized syntax of this subexpression.
    pub fn kind(self) -> RegexKind<'a> {
        let view = |root| Self {
            nodes: self.nodes,
            root,
        };
        match &self.nodes[self.root].kind {
            Kind::Empty => RegexKind::Empty,
            Kind::Epsilon => RegexKind::Epsilon,
            Kind::Literal(ch) => RegexKind::Char(*ch),
            Kind::Universal => RegexKind::Universal,
            Kind::Star(child) => RegexKind::Star(view(*child)),
            Kind::Complement(child) => RegexKind::Complement(view(*child)),
            Kind::Nary(op, children) => {
                let operands = RegexOperands {
                    nodes: self.nodes,
                    ids: children.iter(),
                };
                match op {
                    Op::Concat => RegexKind::Concat(operands),
                    Op::Union => RegexKind::Union(operands),
                    Op::Intersection => RegexKind::Inter(operands),
                }
            }
        }
    }
}

impl<'a> Iterator for RegexOperands<'a> {
    type Item = RegexView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(RegexView {
            nodes: self.nodes,
            root: *self.ids.next()?,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ids.size_hint()
    }
}

impl ExactSizeIterator for RegexOperands<'_> {}

#[cfg(test)]
mod tests;
