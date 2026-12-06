//! Shape/exponent rows with head-indexed, source-ordered static postings.

use num_traits::{One, Signed};
use symrs_core::{ExactConstant, Expr, ExprView};

use super::ir::{CompiledRubiRule, RubiRuleTable, Span, canonical_head};

pub const SHAPE_COUNT: usize = 9;
pub const HEAD_BUCKETS: usize = 65;

/// The compiler places each rule once per admissible row, in the unkeyed
/// posting or under one head from its required signature. Each posting is
/// strictly ascending by rule index. The head vocabulary is lexically sorted.
pub struct RubiDecisionTree {
    table: &'static RubiRuleTable,
    heads: &'static [&'static str],
    buckets: &'static [Span],
    postings: &'static [u32],
}

impl RubiDecisionTree {
    pub const fn new(
        table: &'static RubiRuleTable,
        heads: &'static [&'static str],
        buckets: &'static [Span],
        postings: &'static [u32],
    ) -> Self {
        assert!(heads.len() < HEAD_BUCKETS);
        assert!(buckets.len() == SHAPE_COUNT * HEAD_BUCKETS);
        Self {
            table,
            heads,
            buckets,
            postings,
        }
    }

    pub const fn table(&self) -> &'static RubiRuleTable {
        self.table
    }

    #[cfg(test)]
    pub(super) const fn raw_index_parts(
        &self,
    ) -> (&'static [&'static str], &'static [Span], &'static [u32]) {
        (self.heads, self.buckets, self.postings)
    }

    /// Iterates candidates in stable rule order without scanning excluded heads.
    pub fn candidates(&self, expression: &Expr) -> impl Iterator<Item = &'static CompiledRubiRule> {
        let shape = input_shape(expression);
        let heads = self.signature(expression);
        let mut iter = Candidates {
            tree: self,
            heads,
            active: [&[]; HEAD_BUCKETS],
            len: 0,
        };
        iter.add(shape, 0);
        let mut remaining = heads;
        while remaining != 0 {
            iter.add(shape, remaining.trailing_zeros() as usize + 1);
            remaining &= remaining - 1;
        }
        iter
    }

    fn signature(&self, expression: &Expr) -> u64 {
        let all_heads = u64::MAX
            .checked_shr((64 - self.heads.len()) as u32)
            .unwrap_or(0);
        let mut seen = 0;
        let mut remaining = 4096;
        if collect_heads(expression, 0, &mut remaining, &mut |head| {
            if let Ok(index) = self.heads.binary_search(&canonical_head(head)) {
                seen |= 1 << index;
            }
            seen == all_heads
        }) {
            all_heads
        } else {
            seen
        }
    }
}

struct Candidates<'a> {
    tree: &'a RubiDecisionTree,
    heads: u64,
    active: [&'static [u32]; HEAD_BUCKETS],
    len: usize,
}

impl Candidates<'_> {
    fn add(&mut self, shape: InputShape, bucket: usize) {
        let posting =
            self.tree.buckets[shape as usize * HEAD_BUCKETS + bucket].select(self.tree.postings);
        if !posting.is_empty() {
            self.active[self.len] = posting;
            self.len += 1;
        }
    }
}

impl Iterator for Candidates<'_> {
    type Item = &'static CompiledRubiRule;

    fn next(&mut self) -> Option<Self::Item> {
        while self.len != 0 {
            let mut first = 0;
            for index in 1..self.len {
                if self.active[index][0] < self.active[first][0] {
                    first = index;
                }
            }
            let (rule, rest) = self.active[first].split_first().expect("nonempty posting");
            if rest.is_empty() {
                self.len -= 1;
                self.active[first] = self.active[self.len];
            } else {
                self.active[first] = rest;
            }
            let rule = &self.tree.table.rules()[*rule as usize];
            if rule.key.accepts_heads(self.heads) {
                return Some(rule);
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
enum InputShape {
    Atom,
    Add,
    Mul,
    Call,
    Negative,
    Positive,
    Half,
    Rational,
    Symbolic,
}

fn input_shape(expression: &Expr) -> InputShape {
    match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => InputShape::Atom,
        ExprView::Add(_) => InputShape::Add,
        ExprView::Mul(_) => InputShape::Mul,
        ExprView::Pow { exponent, .. } => integer_power(exponent.is_negative()),
        ExprView::RationalPow { exponent, .. } => rational_power(
            exponent.denom().bits() == 2 && exponent.denom().trailing_zeros() == Some(1),
        ),
        ExprView::Function { function, args } => match (canonical_head(function.name()), args) {
            ("Power" | "real_power", [_, exponent]) | ("exp", [exponent]) => {
                exponent_shape(exponent)
            }
            (name, []) if ExactConstant::from_name(name).is_some() => InputShape::Atom,
            _ => InputShape::Call,
        },
    }
}

fn exponent_shape(exponent: &Expr) -> InputShape {
    match exponent.view() {
        ExprView::Rational(exponent) if exponent.denom().is_one() => {
            integer_power(exponent.is_negative())
        }
        ExprView::Rational(exponent) => rational_power(
            exponent.denom().bits() == 2 && exponent.denom().trailing_zeros() == Some(1),
        ),
        _ => InputShape::Symbolic,
    }
}

fn integer_power(negative: bool) -> InputShape {
    if negative {
        InputShape::Negative
    } else {
        InputShape::Positive
    }
}

fn rational_power(half_integer: bool) -> InputShape {
    if half_integer {
        InputShape::Half
    } else {
        InputShape::Rational
    }
}

fn collect_heads(
    expression: &Expr,
    depth: usize,
    remaining: &mut usize,
    visit: &mut impl FnMut(&str) -> bool,
) -> bool {
    // A truncated traversal must never discard a possibly applicable rule.
    if depth == 128 || *remaining == 0 {
        return true;
    }
    *remaining -= 1;
    let children = match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => return false,
        ExprView::Add(children) | ExprView::Mul(children) => children,
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
            return (is_e(base) && visit("exp"))
                || collect_heads(base, depth + 1, remaining, visit);
        }
        ExprView::Function { function, args } => {
            let name = canonical_head(function.name());
            let name = match (name, args) {
                ("Power" | "real_power", [base, _]) if is_e(base) => "exp",
                _ => name,
            };
            if visit(name) {
                return true;
            }
            args
        }
    };
    children
        .iter()
        .any(|child| collect_heads(child, depth + 1, remaining, visit))
}

fn is_e(expr: &Expr) -> bool {
    matches!(expr.view(), ExprView::Function { function, args: [] } if function.name() == "E")
}
