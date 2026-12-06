use std::cmp::Ordering;

use super::{PackedMonomial, SmallInt, Term};

// The chained Johnson heap stores one cursor per stream and groups equal keys
// during insertion, reducing both comparisons and heap traffic on dense products.
pub(super) fn multiply(left: &[Term], right: &[Term], arity: usize) -> Option<Vec<Term>> {
    PackedTerms::new(left)?.multiply(PackedTerms::new(right)?, arity)
}

type WordTerm = (u64, i64);

struct PackedTerms {
    terms: Vec<WordTerm>,
    key_bound: u64,
    coefficient_bound: u64,
}

impl PackedTerms {
    fn new(terms: &[Term]) -> Option<Self> {
        let mut packed = Self {
            terms: Vec::with_capacity(terms.len()),
            key_bound: 0,
            coefficient_bound: 0,
        };
        for term in terms {
            let key = term.monomial.single_key()?;
            let coefficient = term.coefficient.as_i64()?;
            packed.key_bound |= key;
            packed.coefficient_bound = packed.coefficient_bound.max(coefficient.unsigned_abs());
            packed.terms.push((key, coefficient));
        }
        Some(packed)
    }

    fn multiply(self, right: Self, arity: usize) -> Option<Vec<Term>> {
        // OR bounds each packed lane, so a clear guard proves every pair is carry-free.
        let guards = PackedMonomial::single_guard_mask(arity);
        if (self.key_bound + right.key_bound) & guards != 0 {
            return None;
        }
        let multiplicity = self.terms.len().min(right.terms.len()) as u128;
        let coefficient_bound =
            u128::from(self.coefficient_bound) * u128::from(right.coefficient_bound);
        if coefficient_bound > i64::MAX as u128 / multiplicity {
            return None;
        }

        let shared_support = self.terms.len() == right.terms.len()
            && self.terms.iter().zip(&right.terms).all(|(a, b)| a.0 == b.0);
        Some(if shared_support {
            self.multiply_streams::<true>(&right, arity)
        } else {
            self.multiply_streams::<false>(&right, arity)
        })
    }

    fn multiply_streams<const SHARED_SUPPORT: bool>(
        &self,
        right: &Self,
        arity: usize,
    ) -> Vec<Term> {
        let mut heap = ChainedHeap::new(self.terms.len());
        for (row, &(key, _)) in self.terms.iter().enumerate() {
            // Matching supports allow one heap entry for both reflected pairs.
            let column = if SHARED_SUPPORT { row } else { 0 };
            heap.push(key + right.terms[column].0, row, column);
        }
        let mut result = Vec::with_capacity(right.terms.len());
        while let Some((key, coefficient)) =
            heap.next_term::<SHARED_SUPPORT>(&self.terms, &right.terms)
        {
            if coefficient != 0 {
                result.push(Term {
                    monomial: PackedMonomial::from_single_key(key, arity),
                    coefficient: SmallInt::from(coefficient),
                });
            }
        }
        result
    }
}

struct ChainedHeap {
    nodes: Vec<Node>,
    cursors: Vec<Cursor>,
}

#[derive(Clone, Copy)]
struct Node {
    key: u64,
    head: usize,
}

#[derive(Clone, Copy)]
struct Cursor {
    column: usize,
    next: usize,
}

const END: usize = usize::MAX;

impl ChainedHeap {
    fn new(rows: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(rows),
            cursors: vec![
                Cursor {
                    column: 0,
                    next: END
                };
                rows
            ],
        }
    }

    fn push(&mut self, key: u64, row: usize, column: usize) {
        let mut hole = self.nodes.len();
        let mut insert_at = hole;
        while insert_at != 0 {
            let parent = &mut self.nodes[(insert_at - 1) / 2];
            match key.cmp(&parent.key) {
                Ordering::Less => break,
                Ordering::Equal => {
                    self.cursors[row] = Cursor {
                        column,
                        next: parent.head,
                    };
                    parent.head = row;
                    return;
                }
                Ordering::Greater => insert_at = (insert_at - 1) / 2,
            }
        }
        self.cursors[row] = Cursor { column, next: END };
        let node = Node { key, head: row };
        self.nodes.push(node);
        while hole > insert_at {
            let parent = (hole - 1) / 2;
            self.nodes[hole] = self.nodes[parent];
            hole = parent;
        }
        self.nodes[hole] = node;
    }

    fn pop(&mut self) -> Option<Node> {
        let last = self.nodes.pop()?;
        if self.nodes.is_empty() {
            return Some(last);
        }
        let root = self.nodes[0];
        let mut hole = 0;
        let mut child = 1;
        while child < self.nodes.len() {
            if self
                .nodes
                .get(child + 1)
                .is_some_and(|right| self.nodes[child].key < right.key)
            {
                child += 1;
            }
            if self.nodes[child].key <= last.key {
                break;
            }
            self.nodes[hole] = self.nodes[child];
            hole = child;
            child = 2 * hole + 1;
        }
        self.nodes[hole] = last;
        Some(root)
    }

    fn next_term<const SHARED_SUPPORT: bool>(
        &mut self,
        left: &[WordTerm],
        right: &[WordTerm],
    ) -> Option<WordTerm> {
        let node = self.pop()?;
        let key = node.key;
        let mut coefficient = self.consume::<SHARED_SUPPORT>(node, left, right);
        while self.nodes.first().is_some_and(|node| node.key == key) {
            let node = self.pop().unwrap();
            coefficient += self.consume::<SHARED_SUPPORT>(node, left, right);
        }
        Some((key, coefficient))
    }

    fn consume<const SHARED_SUPPORT: bool>(
        &mut self,
        node: Node,
        left: &[WordTerm],
        right: &[WordTerm],
    ) -> i64 {
        let mut row = node.head;
        let mut coefficient = 0;
        while row != END {
            let Cursor { column, next } = self.cursors[row];
            let (left_key, left_coefficient) = left[row];
            coefficient += left_coefficient * right[column].1;
            if SHARED_SUPPORT && row != column {
                coefficient += left[column].1 * right[row].1;
            }
            if let Some(&(right_key, _)) = right.get(column + 1) {
                self.push(left_key + right_key, row, column + 1);
            }
            row = next;
        }
        coefficient
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn chained_rows_merge_and_cancel_in_descending_order() {
        let left: Vec<_> = (0..41).rev().map(|k| (k * 3, k as i64 % 7 - 3)).collect();
        let right: Vec<_> = (0..29).rev().map(|k| (k * 5, k as i64 % 5 - 2)).collect();
        let mut expected = BTreeMap::new();
        let mut heap = ChainedHeap::new(left.len());
        for (row, &(a, c)) in left.iter().enumerate() {
            heap.push(a + right[0].0, row, 0);
            for &(b, d) in &right {
                *expected.entry(a + b).or_insert(0) += c * d;
            }
        }
        let actual: Vec<_> =
            std::iter::from_fn(|| heap.next_term::<false>(&left, &right)).collect();
        assert_eq!(actual, expected.into_iter().rev().collect::<Vec<_>>());
    }

    #[test]
    fn shared_support_merges_both_reflected_coefficients() {
        let left = [(3, 1), (0, 2)];
        let right = [(3, 5), (0, -3)];
        let mut heap = ChainedHeap::new(left.len());
        for (row, &(key, _)) in left.iter().enumerate() {
            heap.push(key + right[row].0, row, row);
        }
        let terms: Vec<_> = std::iter::from_fn(|| heap.next_term::<true>(&left, &right)).collect();
        assert_eq!(terms, [(6, 5), (3, 7), (0, -6)]);
    }
}
