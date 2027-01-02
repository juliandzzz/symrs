use std::{cmp::Ordering, ops::Add, ops::Range};

use rayon::prelude::*;

use super::{
    PackedMonomial, PolynomialError, Term,
    accumulator::{Accumulator, BigAccumulator, I256, Widening},
    dense, ntt_mul,
};

const PARALLEL_PRODUCT_WORK: usize = 131_072;
const MAX_HEAP_PAIRS: usize = 1 << 28;
// Eight concurrent heaps, each holding at most 64 MiB of (u128, i128) sums.
const MAX_HEAP_TERMS: usize = (64 << 20) / size_of::<(u128, i128)>();

/// The shorter operand supplies the heap rows. Only an exponent layout too
/// wide for a double word (or an exponent overflow) needs the generic frontier.
pub(super) fn multiply(
    left: &[Term],
    right: &[Term],
    arity: usize,
) -> Result<Option<Vec<Term>>, PolynomialError> {
    let (left_bits, left_key) = bounds(left);
    let (right_bits, right_key) = bounds(right);
    // For a fixed output key each row contributes at most one product.
    let multiplicity_bits = usize::BITS - (left.len() - 1).leading_zeros();
    let product = Product {
        left,
        right,
        bits: left_bits + right_bits + u64::from(multiplicity_bits) + 1,
        max_factor_bits: left_bits.max(right_bits),
    };

    if let Some(terms) = dense::multiply(left, right, arity, product.bits, product.max_factor_bits)?
    {
        return Ok(Some(terms));
    }
    product.check_budget(arity)?;

    // Bitwise OR bounds every lane. Clear guards certify carry-free addition.
    if let (Some(a), Some(b)) = (left_key, right_key)
        && (a + b) & PackedMonomial::single_guard_mask(arity) == 0
    {
        return Ok(Some(product.multiply(
            |m| m.single_key().expect("verified single-word operand"),
            |key| PackedMonomial::from_single_key(key, arity),
        )?));
    }

    let Some(layout) = ProductLayout::new(left, right, arity) else {
        return Ok(None);
    };
    Ok(Some(if layout.bits <= 64 {
        product.multiply(
            |m| layout.pack(m) as u64,
            |key| layout.unpack(u128::from(key)),
        )?
    } else {
        product.multiply(|m| layout.pack(m), |key| layout.unpack(key))?
    }))
}

/// Outer `None` requests the arbitrary-precision frontier. Only `Some(None)`
/// certifies non-divisibility. The caller handles zero and monomial divisors.
pub(super) fn divide_exact(
    dividend: &[Term],
    divisor: &[Term],
    arity: usize,
) -> Option<Option<Vec<Term>>> {
    if dividend.is_empty() {
        return Some(Some(Vec::new()));
    }
    let guards = PackedMonomial::single_guard_mask(arity);
    if let (Some(a), Some(b)) = (bounds(dividend).1, bounds(divisor).1)
        && (a + b) & guards == 0
    {
        // Each quotient degree is at most the corresponding dividend degree.
        // The lane-wise OR is a cheap upper bound, even for an inexact trial.
        return Division {
            dividend,
            divisor,
            guards,
            bound: a,
        }
        .run(
            |m| m.single_key().expect("verified single-word operand"),
            |key| PackedMonomial::from_single_key(key, arity),
        );
    }

    if arity > 128 {
        return None;
    }
    let mut widths = maxima(dividend, arity);
    let mut bits = 0;
    let mut guards = 0u128;
    let mut bound = 0u128;
    for (width, other) in widths.iter_mut().zip(maxima(divisor, arity)) {
        // Degrees add in each variable over Z. Enforce this bound at emission
        // so even an inexact trial can never carry into the next lane.
        let Some(degree) = width.checked_sub(other) else {
            return Some(None);
        };
        *width = u32::BITS - width.leading_zeros() + 1;
        bits += *width;
        if bits > 128 {
            return None;
        }
        guards = (guards << *width) | (1 << (*width - 1));
        bound = (bound << *width) | u128::from(degree);
    }
    let layout = ProductLayout { widths, bits };
    if bits <= 64 {
        Division {
            dividend,
            divisor,
            guards: guards as u64,
            bound: bound as u64,
        }
        .run(
            |m| layout.pack(m) as u64,
            |key| layout.unpack(u128::from(key)),
        )
    } else {
        Division {
            dividend,
            divisor,
            guards,
            bound,
        }
        .run(|m| layout.pack(m), |key| layout.unpack(key))
    }
}

struct Division<'a, K> {
    dividend: &'a [Term],
    divisor: &'a [Term],
    guards: K,
    bound: K,
}

impl<K: Key + num_traits::PrimInt + num_traits::WrappingSub> Division<'_, K> {
    fn run(
        &self,
        pack: impl Fn(&PackedMonomial) -> K,
        unpack: impl Fn(K) -> PackedMonomial,
    ) -> Option<Option<Vec<Term>>> {
        // Widen word products into the accumulator; only retry with checked
        // double-word products if a factor or quotient needs more than a word.
        self.quotient::<i64>(&pack, &unpack)
            .or_else(|| self.quotient::<i128>(&pack, &unpack))
    }

    fn quotient<C: Copy + TryFrom<i128> + Into<i128>>(
        &self,
        pack: &impl Fn(&PackedMonomial) -> K,
        unpack: &impl Fn(K) -> PackedMonomial,
    ) -> Option<Option<Vec<Term>>> {
        let (leading, tail) = self.divisor.split_first()?;
        let lead_key = pack(&leading.monomial);
        let lead = leading.coefficient.as_i128()?;
        let tail = tail
            .iter()
            .map(|term| {
                let value = C::try_from(term.coefficient.as_i128()?).ok()?;
                Some((pack(&term.monomial), value))
            })
            .collect::<Option<Vec<_>>>()?;
        let mut pending = self
            .dividend
            .iter()
            .map(|term| (pack(&term.monomial), &term.coefficient))
            .peekable();
        // Transpose the product matrix: one cursor per divisor-tail term,
        // not per quotient term. Rows caught up to the growing quotient wait
        // off-heap; every other row exposes just its largest pending product.
        let mut heap = ChainedHeap::<K>::new(tail.len());
        let mut waiting = (0..tail.len()).collect::<Vec<_>>();
        let mut quotient = Vec::<(K, C)>::with_capacity(self.dividend.len().min(4096));
        while let Some(key) = pending.peek().map(|term| term.0).max(heap.leading()) {
            symrs_core::check_cancelled().ok()?;
            let value = match pending.next_if(|term| term.0 == key) {
                Some((_, value)) => value.as_i128()?,
                None => 0,
            };
            let coefficient = heap.subtract_products(key, value, &tail, &quotient, &mut waiting)?;
            if coefficient == 0 {
                continue;
            }
            let monomial = key.wrapping_sub(&lead_key);
            if (monomial | self.bound.wrapping_sub(&monomial)) & self.guards != K::zero() {
                return Some(None);
            }
            let value = coefficient.checked_div(lead)?;
            if value * lead != coefficient {
                return Some(None);
            }
            let value = C::try_from(value).ok()?;
            for row in waiting.drain(..) {
                heap.push(tail[row].0 + monomial, row, quotient.len());
            }
            quotient.push((monomial, value));
        }
        let terms = quotient
            .into_iter()
            .map(|(key, value)| Term {
                monomial: unpack(key),
                coefficient: i128::finish(value.into()),
            })
            .collect();
        Some(Some(terms))
    }
}

fn bounds(terms: &[Term]) -> (u64, Option<u64>) {
    let mut bits = 0;
    let mut key = Some(0);
    for term in terms {
        bits = bits.max(term.coefficient.bits());
        key = key.zip(term.monomial.single_key()).map(|(a, b)| a | b);
    }
    (bits, key)
}

fn maxima(terms: &[Term], arity: usize) -> Vec<u32> {
    let mut degrees = vec![0u32; arity];
    for term in terms {
        for (degree, exponent) in degrees.iter_mut().zip(term.monomial.exponents()) {
            *degree = (*degree).max(exponent);
        }
    }
    degrees
}

/// Put the first variable at the most significant end for lex. Products
/// only need the sum widths; division reserves a borrow guard in each lane.
struct ProductLayout {
    widths: Vec<u32>,
    bits: u32,
}

impl ProductLayout {
    fn new(left: &[Term], right: &[Term], arity: usize) -> Option<Self> {
        if arity > 128 {
            return None;
        }
        let mut widths = maxima(left, arity);
        let mut bits = 0;
        for (width, other) in widths.iter_mut().zip(maxima(right, arity)) {
            let degree = width.checked_add(other)?;
            *width = (u32::BITS - degree.leading_zeros()).max(1);
            bits += *width;
        }
        (bits <= 128).then_some(Self { widths, bits })
    }

    fn pack(&self, monomial: &PackedMonomial) -> u128 {
        monomial
            .exponents()
            .zip(&self.widths)
            .fold(0, |key, (e, width)| (key << width) | u128::from(e))
    }

    fn unpack(&self, mut key: u128) -> PackedMonomial {
        let mut scratch = [0; 128];
        let exponents = &mut scratch[..self.widths.len()];
        for (exponent, &width) in exponents.iter_mut().zip(&self.widths).rev() {
            *exponent = (key & ((1u128 << width) - 1)) as u32;
            key >>= width;
        }
        PackedMonomial::new(exponents)
    }
}

struct Product<'a> {
    left: &'a [Term],
    right: &'a [Term],
    bits: u64,
    max_factor_bits: u64,
}

impl Product<'_> {
    fn check_budget(&self, arity: usize) -> Result<(), PolynomialError> {
        let pairs = self.left.len().saturating_mul(self.right.len());
        if pairs <= ntt_mul::MAX_DIRECT_PAIRS {
            return Ok(());
        }
        if pairs > MAX_HEAP_PAIRS || self.bits > 126 {
            return Err(PolynomialError::ResourceLimit(format!(
                "heap product requires {pairs} pairs at {} bits (limits: {MAX_HEAP_PAIRS} pairs, 126 bits)",
                self.bits
            )));
        }

        // At most C(degree + arity, arity) distinct output keys, regardless
        // of the size (or representability) of the Kronecker box.
        let degree = |terms: &[Term]| {
            terms
                .iter()
                .map(|t| t.monomial.total_degree())
                .max()
                .expect("nonempty product operand")
        };
        let total = u128::from(degree(self.left)) + u128::from(degree(self.right));
        let mut terms = 1;
        for i in 1..=arity as u128 {
            terms = terms * (total + i) / i;
            if terms > MAX_HEAP_TERMS as u128 {
                return Err(PolynomialError::ResourceLimit(format!(
                    "heap output bound exceeds {} terms for {pairs} pairs",
                    MAX_HEAP_TERMS
                )));
            }
        }
        Ok(())
    }

    fn multiply<K: Key>(
        &self,
        pack: impl Fn(&PackedMonomial) -> K,
        unpack: impl Fn(K) -> PackedMonomial + Sync,
    ) -> Result<Vec<Term>, symrs_core::Cancelled> {
        match self.bits {
            0..=62 => self.accumulate::<K, i64>(pack, unpack),
            63..=126 if self.max_factor_bits <= 63 => self.accumulate::<K, Widening>(pack, unpack),
            63..=126 => self.accumulate::<K, i128>(pack, unpack),
            127..=254 => self.accumulate::<K, I256>(pack, unpack),
            _ => self.accumulate::<K, BigAccumulator>(pack, unpack),
        }
    }

    fn accumulate<K: Key, A: Accumulator>(
        &self,
        pack: impl Fn(&PackedMonomial) -> K,
        unpack: impl Fn(K) -> PackedMonomial + Sync,
    ) -> Result<Vec<Term>, symrs_core::Cancelled> {
        let prepare = |terms: &[Term]| {
            terms
                .iter()
                .map(|term| (pack(&term.monomial), A::pack(&term.coefficient)))
                .collect::<Vec<_>>()
        };
        let left = prepare(self.left);
        let right = (!std::ptr::eq(self.left, self.right)).then(|| prepare(self.right));
        let streams = Streams::<K, A> {
            left: &left,
            right: right.as_deref().unwrap_or(&left),
            bits: self.bits,
        };
        let shared_support = streams.left.len() == streams.right.len()
            && streams
                .left
                .iter()
                .zip(streams.right)
                .all(|(a, b)| a.0 == b.0);
        let sums = if shared_support {
            streams.multiply::<true>()
        } else {
            streams.multiply::<false>()
        }?;
        let decode = |(key, sum)| Term {
            monomial: unpack(key),
            coefficient: A::finish(sum),
        };
        Ok(if sums.len() >= 16_384 {
            sums.into_par_iter().map(decode).collect()
        } else {
            sums.into_iter().map(decode).collect()
        })
    }
}

trait Key: Copy + Ord + Add<Output = Self> + Send + Sync {}
impl Key for u64 {}
impl Key for u128 {}

struct Streams<'a, K, A: Accumulator> {
    left: &'a [(K, A::Factor)],
    right: &'a [(K, A::Factor)],
    bits: u64,
}

impl<K: Key, A: Accumulator> Streams<'_, K, A> {
    fn multiply<const SHARED_SUPPORT: bool>(
        &self,
    ) -> Result<Vec<(K, A::Sum)>, symrs_core::Cancelled> {
        let rows = self.left.len();
        let work = rows.saturating_mul(self.right.len());
        if rows < 64 || work < PARALLEL_PRODUCT_WORK || rayon::current_num_threads() == 1 {
            return self.chunk::<SHARED_SUPPORT>(0..rows);
        }
        // Above the normal direct budget, cap the unmerged streams at
        // eight times 2^21 keys of at most 32 bytes each.
        let max_chunks = if work > ntt_mul::MAX_DIRECT_PAIRS {
            8
        } else {
            32
        };
        let chunks = (rayon::current_num_threads() * 2)
            .min(max_chunks)
            .min(rows / 16)
            .min(work / 32_768);
        let boundary = |i: usize| {
            if SHARED_SUPPORT {
                // A triangular suffix of n rows has approximately n²/2 pairs.
                let area = (rows as u128).pow(2) * (chunks - i) as u128 / chunks as u128;
                rows - area.isqrt() as usize
            } else {
                rows * i / chunks
            }
        };
        let active = symrs_core::ActiveCancellation::snapshot();
        (0..chunks)
            .into_par_iter()
            .map(|i| active.enter(|| self.chunk::<SHARED_SUPPORT>(boundary(i)..boundary(i + 1))))
            .try_reduce_with(|left, right| {
                active.check()?;
                Ok(merge(left, right))
            })
            .expect("nonempty partition")
    }

    fn chunk<const SHARED_SUPPORT: bool>(
        &self,
        rows: Range<usize>,
    ) -> Result<Vec<(K, A::Sum)>, symrs_core::Cancelled> {
        let mut heap = ChainedHeap::new(rows.len());
        let offset = rows.start;
        for row in rows {
            // With matching supports, the upper triangle covers both reflections.
            let column = if SHARED_SUPPORT { row } else { 0 };
            heap.push(
                self.left[row].0 + self.right[column].0,
                row - offset,
                column,
            );
        }
        heap.drain::<A, SHARED_SUPPORT>(self.left, self.right, offset, self.bits)
    }
}

fn merge<K: Key, C: Default + PartialEq + std::ops::AddAssign>(
    left: Vec<(K, C)>,
    right: Vec<(K, C)>,
) -> Vec<(K, C)> {
    let mut result = Vec::with_capacity(left.len() + right.len());
    let mut a = left.into_iter().peekable();
    let mut b = right.into_iter().peekable();
    while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
        match x.0.cmp(&y.0) {
            Ordering::Greater => result.push(a.next().unwrap()),
            Ordering::Less => result.push(b.next().unwrap()),
            Ordering::Equal => {
                let (key, mut sum) = a.next().unwrap();
                sum += b.next().unwrap().1;
                if sum != C::default() {
                    result.push((key, sum));
                }
            }
        }
    }
    result.extend(a);
    result.extend(b);
    result
}

struct ChainedHeap<K> {
    recent: usize,
    nodes: Vec<Node<K>>,
    cursors: Vec<Cursor>,
}

#[derive(Clone, Copy)]
struct Node<K> {
    key: K,
    head: usize,
}

#[derive(Clone, Copy)]
struct Cursor {
    column: usize,
    next: usize,
}

const END: usize = usize::MAX;

impl<K: Key> ChainedHeap<K> {
    fn new(rows: usize) -> Self {
        Self {
            recent: 0,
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

    fn leading(&self) -> Option<K> {
        self.nodes.first().map(|node| node.key)
    }

    fn subtract_products<C: Copy + Into<i128>>(
        &mut self,
        key: K,
        mut coefficient: i128,
        tail: &[(K, C)],
        quotient: &[(K, C)],
        waiting: &mut Vec<usize>,
    ) -> Option<i128> {
        while self.leading() == Some(key) {
            let mut row = self.pop().expect("matching root").head;
            while row != END {
                let Cursor { column, next } = self.cursors[row];
                let (factor_key, factor) = tail[row];
                let product = factor.into().checked_mul(quotient[column].1.into())?;
                coefficient = coefficient.checked_sub(product)?;
                if let Some(&(successor, _)) = quotient.get(column + 1) {
                    self.push(factor_key + successor, row, column + 1);
                } else {
                    waiting.push(row);
                }
                row = next;
            }
        }
        Some(coefficient)
    }

    fn drain<A: Accumulator, const SHARED_SUPPORT: bool>(
        mut self,
        left: &[(K, A::Factor)],
        right: &[(K, A::Factor)],
        offset: usize,
        bits: u64,
    ) -> Result<Vec<(K, A::Sum)>, symrs_core::Cancelled> {
        let mut sums = Vec::with_capacity(right.len());
        let mut sum = A::new(bits);
        while let Some(mut node) = self.pop() {
            symrs_core::check_cancelled()?;
            let key = node.key;
            loop {
                let mut index = node.head;
                while index != END {
                    let row = index + offset;
                    let Cursor { column, next } = self.cursors[index];
                    sum.add_product(&left[row].1, &right[column].1);
                    if SHARED_SUPPORT && row != column {
                        sum.add_product(&left[column].1, &right[row].1);
                    }
                    if let Some((right_key, _)) = right.get(column + 1) {
                        self.push(left[row].0 + *right_key, index, column + 1);
                    }
                    index = next;
                }
                if self.leading() != Some(key) {
                    break;
                }
                node = self.pop().expect("matching root");
            }
            let coefficient = sum.take();
            if coefficient != A::Sum::default() {
                sums.push((key, coefficient));
            }
        }
        Ok(sums)
    }

    #[inline]
    fn push(&mut self, key: K, row: usize, column: usize) {
        // Dense rows often advance to the same successor. A stale hint after
        // a pop is harmless: chaining still requires an exact key match.
        if let Some(last) = self.nodes.get_mut(self.recent)
            && last.key == key
        {
            self.cursors[row] = Cursor {
                column,
                next: last.head,
            };
            last.head = row;
            return;
        }
        self.insert(key, row, column);
    }

    fn insert(&mut self, key: K, row: usize, column: usize) {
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
                    self.recent = (insert_at - 1) / 2;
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
        self.recent = hole;
    }

    fn pop(&mut self) -> Option<Node<K>> {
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
}

#[cfg(test)]
mod products {
    use std::{hint::black_box, time::Instant};

    use num_bigint::BigInt;

    use super::*;
    use crate::{CompactPoly, SmallInt, Symbol};

    // Random nonzero signed coefficients on a box with optional holes.
    fn operand(side: u32, arity: usize, bits: u32, mut seed: u64, holes: bool) -> CompactPoly {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let count = side.pow(arity as u32);
        let mut terms = Vec::new();
        for mut key in (0..count).rev() {
            if holes && key != count - 1 && key != 0 && next().is_multiple_of(3) {
                continue;
            }
            let mut powers = vec![0; arity];
            for power in powers.iter_mut().rev() {
                *power = key % side;
                key /= side;
            }
            let mut coefficient = BigInt::from(1);
            for offset in (0..bits - 1).step_by(64) {
                let width = (bits - 1 - offset).min(64);
                coefficient = (coefficient << width) + (next() >> (64 - width));
            }
            if next() & 1 == 0 {
                coefficient = -coefficient;
            }
            terms.push((PackedMonomial::new(&powers), SmallInt::from(coefficient)));
        }
        let variables = (0..arity).map(|i| Symbol::new(format!("x{i}"))).collect();
        CompactPoly::from_sorted_terms(variables, terms).unwrap()
    }

    // Invoke the packed heap directly; packed_heap::multiply itself dispatches
    // dense operands back to the transform and would be a circular oracle.
    fn heap(a: &CompactPoly, b: &CompactPoly, bits: u32) -> Vec<Term> {
        let layout = ProductLayout::new(&a.terms, &b.terms, a.variables.len()).unwrap();
        let product = Product {
            left: &a.terms,
            right: &b.terms,
            bits: u64::from(2 * bits + a.terms.len().next_power_of_two().ilog2() + 1),
            max_factor_bits: u64::from(bits),
        };
        product
            .multiply(|m| layout.pack(m), |k| layout.unpack(k))
            .unwrap()
    }

    #[test]
    fn dispatch_matches_the_heap_across_widths_and_box_shapes() {
        for (arity, side, bits, holes) in [
            (1, 129, 8, false),
            (1, 257, 40, false),
            (1, 513, 72, false),
            (1, 258, 256, true),
            (1, 1025, 24, true),
            (3, 8, 8, false),
            (3, 8, 37, true),
            (3, 7, 101, false),
            (4, 5, 9, false),
            (4, 5, 86, true),
        ] {
            let a = operand(side, arity, bits, 471, holes);
            let b = operand(side, arity, bits, 831, holes);
            assert_eq!(
                a.mul(&b).unwrap().terms,
                heap(&a, &b, bits),
                "arity={arity}, side={side}, bits={bits}"
            );
        }
    }

    #[test]
    fn affine_boxes_preserve_carries_and_cancelled_coefficients() {
        let mut a = operand(8, 3, 8, 91, true);
        for term in &mut a.terms {
            let m = &term.monomial;
            term.monomial = PackedMonomial::new(&[
                3 + 15_007 * m.exponent(0),
                4 + 8_203 * m.exponent(1),
                2 + 9_013 * m.exponent(2),
            ]);
        }
        let mut b = a.clone();
        for term in &mut b.terms {
            if term.monomial.exponent(2) % 2 == 1 {
                term.coefficient = term.coefficient.neg();
            }
        }
        let product = a.mul(&b).unwrap();
        assert_eq!(product.terms, heap(&a, &b, 8));
        assert!(
            product
                .terms
                .iter()
                .all(|t| t.monomial.exponent(2) % 2 == 0)
        );
    }

    #[test]
    fn folded_endpoint_collision_cancels_without_losing_either_term() {
        let mut a = operand(257, 1, 8, 177, false);
        let mut b = operand(257, 1, 8, 491, false);
        a.terms[256].coefficient = a.terms[0].coefficient.clone();
        b.terms[256].coefficient = b.terms[0].coefficient.neg();
        assert_eq!(a.mul(&b).unwrap().terms, heap(&a, &b, 8));
        b.terms.pop();
        assert_eq!(a.mul(&b).unwrap().terms, heap(&a, &b, 8));
    }

    #[test]
    #[ignore = "release-only single-thread CompactPoly dispatch timings"]
    fn compact_product_timings() {
        for (arity, side) in [
            (1, 129),
            (1, 257),
            (1, 513),
            (1, 1025),
            (1, 2049),
            (3, 10),
            (4, 6),
        ] {
            for bits in [8, 24, 40] {
                let a = operand(side, arity, bits, 47, false);
                let b = operand(side, arity, bits, 83, false);
                let oracle = heap(&a, &b, bits);
                let run = || black_box(&a).mul(black_box(&b)).unwrap();
                assert_eq!(oracle, run().terms);
                let rounds = (32_768 / a.terms.len()).max(4);
                let mut samples = [0; 7];
                for sample in &mut samples {
                    let start = Instant::now();
                    for _ in 0..rounds {
                        black_box(run());
                    }
                    *sample = start.elapsed().as_nanos() / rounds as u128;
                }
                samples.sort_unstable();
                eprintln!(
                    "arity={arity} side={side} bits={bits} median={} ns",
                    samples[3]
                );
            }
        }
    }
}
