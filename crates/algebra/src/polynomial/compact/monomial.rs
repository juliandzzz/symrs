//! Monomial exponent vectors packed into guard-bitted fixed-width lanes: one
//! `u64` through arity seven, two through twenty, and a boxed-slice fallback beyond.

use std::cmp::Ordering;

/// Bits reserved in a single packed word for the arity tag.
const SINGLE_TAG_BITS: u32 = 6;
/// The arity tag occupies the top six bits of the single word.
const SINGLE_TAG_SHIFT: u32 = 58;
const SINGLE_DATA_MASK: u64 = (1u64 << SINGLE_TAG_SHIFT) - 1;
const DUAL_TAG_SHIFT: u32 = 122;
const DUAL_DATA_MASK: u128 = (1u128 << DUAL_TAG_SHIFT) - 1;
const TAG_MASK: u64 = (1u64 << SINGLE_TAG_BITS) - 1;

/// A monomial exponent vector with an inline fixed-lane representation.
///
/// The representation is canonical: a given exponent vector always selects
/// the same layout, so `Eq`, `Hash`, and `Ord` agree even though the type has
/// three storage forms.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PackedMonomial(Repr);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum Repr {
    Single(u64),
    Dual([u64; 2]),
    Wide(Box<[u32]>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Layout {
    Single,
    Dual,
}

#[derive(Clone, Copy)]
struct Packed {
    word: u128,
    stride: u32,
    arity: usize,
    layout: Layout,
}

impl PackedMonomial {
    /// Packs an exponent vector, choosing the narrowest canonical layout.
    pub fn new(exponents: &[u32]) -> Self {
        Self(Repr::pack(exponents))
    }

    /// Returns the zero exponent vector of the requested arity.
    pub fn zero(arity: usize) -> Self {
        if single_stride(arity).is_some() {
            Self(Repr::Single((arity as u64) << SINGLE_TAG_SHIFT))
        } else if dual_stride(arity).is_some() {
            let word = (arity as u128) << DUAL_TAG_SHIFT;
            Self(Repr::Dual([word as u64, (word >> 64) as u64]))
        } else {
            Self(Repr::Wide(vec![0; arity].into_boxed_slice()))
        }
    }

    /// Iterates over the exponents in variable order.
    pub fn exponents(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        Exponents::new(self)
    }

    /// Returns the exponent of one variable; panics when `index >= arity`.
    pub fn exponent(&self, index: usize) -> u32 {
        let arity = self.arity();
        assert!(
            index < arity,
            "monomial exponent index {index} out of bounds for arity {arity}"
        );
        match &self.0 {
            Repr::Single(word) => {
                let stride = single_stride(arity).expect("single layout has a stride");
                ((word >> lane_shift(stride, arity, index)) & lane_data_mask(stride) as u64) as u32
            }
            Repr::Dual(words) => {
                let stride = dual_stride(arity).expect("dual layout has a stride");
                let word = u128::from(words[0]) | (u128::from(words[1]) << 64);
                ((word >> lane_shift(stride, arity, index)) & lane_data_mask(stride)) as u32
            }
            Repr::Wide(exponents) => exponents[index],
        }
    }

    /// Returns the sum of all exponents.
    pub fn total_degree(&self) -> u64 {
        self.exponents().map(u64::from).sum()
    }

    /// Returns the product when every summed exponent still fits in `u32`.
    pub fn mul(&self, other: &Self) -> Option<Self> {
        if let Some((left, right)) = self.packed_pair(other) {
            let guards = guard_mask(left.stride, left.arity);
            let sum = left.word + right.word;
            if sum & guards == 0 {
                return Some(Self::from_packed_parts(sum, left.arity, left.layout));
            }
            // Only a 32-bit data lane can exceed `u32::MAX` when its guard bit fires.
            if left.stride == 33 {
                return None;
            }
            let exponents = decode_lane_sums(sum, left.stride, left.arity);
            return Some(Self(Repr::Wide(exponents.into_boxed_slice())));
        }
        self.mul_fallback(other)
    }

    /// Returns the exact quotient when the divisor's exponents divide each one.
    pub fn div_exact(&self, other: &Self) -> Option<Self> {
        if let Some((left, right)) = self.packed_pair(other) {
            let guards = guard_mask(left.stride, left.arity);
            let difference = (left.word | guards) - right.word;
            if difference & guards != guards {
                return None;
            }
            return Some(Self::from_packed_parts(
                difference & !guards,
                left.arity,
                left.layout,
            ));
        }
        self.div_exact_fallback(other)
    }

    /// Compares by total degree first and lexicographically on ties.
    pub fn cmp_grlex(&self, other: &Self) -> Ordering {
        self.total_degree()
            .cmp(&other.total_degree())
            .then_with(|| self.cmp(other))
    }

    /// Returns the tag-free packed word of a single-word monomial.
    pub(super) fn single_key(&self) -> Option<u64> {
        match &self.0 {
            Repr::Single(word) => Some(word & SINGLE_DATA_MASK),
            Repr::Dual(_) | Repr::Wide(_) => None,
        }
    }

    /// Rebuilds a single-word monomial from a tag-free packed word.
    pub(super) fn from_single_key(word: u64, arity: usize) -> Self {
        debug_assert!(
            single_stride(arity).is_some(),
            "arity {arity} is not single-packed"
        );
        debug_assert_eq!(
            word & !SINGLE_DATA_MASK,
            0,
            "single key uses the arity tag bits"
        );
        Self(Repr::Single(word | ((arity as u64) << SINGLE_TAG_SHIFT)))
    }

    /// Returns the guard-bit mask for a single-word layout, or zero otherwise.
    pub(super) fn single_guard_mask(arity: usize) -> u64 {
        let Some(stride) = single_stride(arity) else {
            return 0;
        };
        let mut mask = 0u64;
        for index in 0..arity {
            mask |= 1u64 << (stride * index as u32 + (stride - 1));
        }
        mask
    }

    fn arity(&self) -> usize {
        match &self.0 {
            Repr::Single(word) => ((word >> SINGLE_TAG_SHIFT) & TAG_MASK) as usize,
            Repr::Dual(words) => {
                let word = u128::from(words[0]) | (u128::from(words[1]) << 64);
                ((word >> DUAL_TAG_SHIFT) as u64 & TAG_MASK) as usize
            }
            Repr::Wide(exponents) => exponents.len(),
        }
    }

    /// Returns the tag-free data word and lane geometry for inline layouts.
    fn packed_view(&self) -> Option<Packed> {
        match &self.0 {
            Repr::Single(word) => {
                let arity = self.arity();
                Some(Packed {
                    word: u128::from(word & SINGLE_DATA_MASK),
                    stride: single_stride(arity)?,
                    arity,
                    layout: Layout::Single,
                })
            }
            Repr::Dual(words) => {
                let arity = self.arity();
                let word = u128::from(words[0]) | (u128::from(words[1]) << 64);
                Some(Packed {
                    word: word & DUAL_DATA_MASK,
                    stride: dual_stride(arity)?,
                    arity,
                    layout: Layout::Dual,
                })
            }
            Repr::Wide(_) => None,
        }
    }

    fn packed_pair(&self, other: &Self) -> Option<(Packed, Packed)> {
        let left = self.packed_view()?;
        let right = other.packed_view()?;
        (left.stride == right.stride && left.arity == right.arity && left.layout == right.layout)
            .then_some((left, right))
    }

    fn from_packed_parts(word: u128, arity: usize, layout: Layout) -> Self {
        match layout {
            Layout::Single => {
                debug_assert!(word <= u128::from(SINGLE_DATA_MASK));
                Self(Repr::Single(
                    word as u64 | ((arity as u64) << SINGLE_TAG_SHIFT),
                ))
            }
            Layout::Dual => {
                debug_assert!(word <= DUAL_DATA_MASK);
                let word = word | ((arity as u128) << DUAL_TAG_SHIFT);
                Self(Repr::Dual([word as u64, (word >> 64) as u64]))
            }
        }
    }

    fn mul_fallback(&self, other: &Self) -> Option<Self> {
        let arity = self.arity().max(other.arity());
        let mut exponents = vec![0u32; arity];
        for (index, exponent) in self.exponents().enumerate() {
            exponents[index] = exponent;
        }
        for (index, exponent) in other.exponents().enumerate() {
            let sum = u64::from(exponents[index]) + u64::from(exponent);
            exponents[index] = sum.try_into().ok()?;
        }
        Some(Self::new(&exponents))
    }

    fn div_exact_fallback(&self, other: &Self) -> Option<Self> {
        let self_arity = self.arity();
        let other_arity = other.arity();
        let arity = self_arity.max(other_arity);
        let mut exponents = Vec::with_capacity(arity);
        for index in 0..arity {
            let dividend = if index < self_arity {
                self.exponent(index)
            } else {
                0
            };
            let divisor = if index < other_arity {
                other.exponent(index)
            } else {
                0
            };
            exponents.push(dividend.checked_sub(divisor)?);
        }
        Some(Self::new(&exponents))
    }

    fn cmp_lex(&self, other: &Self) -> Ordering {
        if let Some((left, right)) = self.packed_pair(other) {
            return left.word.cmp(&right.word);
        }
        let left_arity = self.arity();
        let right_arity = other.arity();
        let common = left_arity.min(right_arity);
        for index in 0..common {
            let order = self.exponent(index).cmp(&other.exponent(index));
            if order != Ordering::Equal {
                return order;
            }
        }
        left_arity.cmp(&right_arity)
    }
}

impl Repr {
    fn pack(exponents: &[u32]) -> Self {
        let arity = exponents.len();
        if let Some(stride) = single_stride(arity) {
            let data_mask = lane_data_mask(stride) as u64;
            if exponents
                .iter()
                .all(|&exponent| u64::from(exponent) <= data_mask)
            {
                let mut word = 0u64;
                for (index, &exponent) in exponents.iter().enumerate() {
                    word |= u64::from(exponent) << lane_shift(stride, arity, index);
                }
                return Self::Single(word | ((arity as u64) << SINGLE_TAG_SHIFT));
            }
        } else if let Some(stride) = dual_stride(arity) {
            let data_mask = lane_data_mask(stride);
            if exponents
                .iter()
                .all(|&exponent| u128::from(exponent) <= data_mask)
            {
                let mut word = 0u128;
                for (index, &exponent) in exponents.iter().enumerate() {
                    word |= u128::from(exponent) << lane_shift(stride, arity, index);
                }
                return Self::Dual([
                    (word | ((arity as u128) << DUAL_TAG_SHIFT)) as u64,
                    ((word | ((arity as u128) << DUAL_TAG_SHIFT)) >> 64) as u64,
                ]);
            }
        }
        Self::Wide(exponents.into())
    }
}

impl Ord for PackedMonomial {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_lex(other)
    }
}

impl PartialOrd for PackedMonomial {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The fixed lane stride for the single-word layout, by arity.
const fn single_stride(arity: usize) -> Option<u32> {
    match arity {
        0 | 1 => Some(33),
        2..=7 => Some(SINGLE_TAG_SHIFT / arity as u32),
        _ => None,
    }
}

/// The fixed lane stride for the two-word layout, by arity.
const fn dual_stride(arity: usize) -> Option<u32> {
    match arity {
        8..=13 => Some(9),
        14..=20 => Some(6),
        _ => None,
    }
}

const fn lane_data_mask(stride: u32) -> u128 {
    (1u128 << (stride - 1)) - 1
}

const fn lane_shift(stride: u32, arity: usize, index: usize) -> u32 {
    stride * (arity - 1 - index) as u32
}

fn guard_mask(stride: u32, arity: usize) -> u128 {
    (0..arity).fold(0, |mask, index| {
        mask | (1u128 << (stride * index as u32 + (stride - 1)))
    })
}

fn decode_lane_sums(sum: u128, stride: u32, arity: usize) -> Vec<u32> {
    let mask = (1u128 << stride) - 1;
    (0..arity)
        .map(|index| ((sum >> lane_shift(stride, arity, index)) & mask) as u32)
        .collect()
}

struct Exponents<'a> {
    inner: ExponentsInner<'a>,
}

enum ExponentsInner<'a> {
    Packed {
        word: u128,
        mask: u128,
        stride: u32,
        arity: usize,
        index: usize,
    },
    Wide(std::slice::Iter<'a, u32>),
}

impl<'a> Exponents<'a> {
    fn new(monomial: &'a PackedMonomial) -> Self {
        let inner = match monomial.packed_view() {
            Some(packed) => ExponentsInner::Packed {
                word: packed.word,
                mask: lane_data_mask(packed.stride),
                stride: packed.stride,
                arity: packed.arity,
                index: 0,
            },
            None => match &monomial.0 {
                Repr::Wide(exponents) => ExponentsInner::Wide(exponents.iter()),
                Repr::Single(_) | Repr::Dual(_) => unreachable!("inline layout has a packed view"),
            },
        };
        Self { inner }
    }
}

impl Iterator for Exponents<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        match &mut self.inner {
            ExponentsInner::Packed {
                word,
                mask,
                stride,
                arity,
                index,
            } => {
                if *index >= *arity {
                    return None;
                }
                let value = ((*word >> lane_shift(*stride, *arity, *index)) & *mask) as u32;
                *index += 1;
                Some(value)
            }
            ExponentsInner::Wide(iter) => iter.next().copied(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len();
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for Exponents<'_> {
    fn len(&self) -> usize {
        match &self.inner {
            ExponentsInner::Packed { arity, index, .. } => arity - index,
            ExponentsInner::Wide(iter) => iter.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn vector(monomial: &PackedMonomial) -> Vec<u32> {
        monomial.exponents().collect()
    }

    fn single(monomial: &PackedMonomial) -> u64 {
        monomial.single_key().expect("single layout")
    }

    #[test]
    fn arities_round_trip_and_zero_is_canonical() {
        for arity in 0..=24 {
            let exponents = (0..arity)
                .map(|i| (i as u32 * 3 + 1) & 0x7F)
                .collect::<Vec<_>>();
            let monomial = PackedMonomial::new(&exponents);
            assert_eq!(vector(&monomial), exponents);
            assert_eq!(monomial.exponents().len(), arity);
            assert_eq!(
                monomial.total_degree(),
                exponents.iter().map(|&e| u64::from(e)).sum::<u64>()
            );
            let zero = PackedMonomial::zero(arity);
            assert_eq!(vector(&zero), vec![0; arity]);
            assert_eq!(zero, PackedMonomial::new(&vec![0; arity]));
        }
    }

    #[test]
    fn common_multivariable_work_stays_in_the_single_word() {
        for arity in 2..=7 {
            let left = PackedMonomial::new(&(0..arity).map(|i| i as u32 + 1).collect::<Vec<_>>());
            let right = PackedMonomial::new(&(0..arity).map(|i| i as u32 + 2).collect::<Vec<_>>());
            let product = left.mul(&right).expect("product");
            assert_eq!(
                vector(&product),
                (0..arity).map(|i| i as u32 * 2 + 3).collect::<Vec<_>>()
            );
            let sum = single(&left) + single(&right);
            assert_eq!(sum & PackedMonomial::single_guard_mask(arity), 0);
            assert_eq!(PackedMonomial::from_single_key(sum, arity), product);
        }
    }

    #[test]
    fn multiplication_overflow_promotes_and_zero_pads() {
        let left = PackedMonomial::new(&[8191, 0, 0, 0]);
        let right = PackedMonomial::new(&[1, 0, 0, 0]);
        assert_ne!(
            (single(&left) + single(&right)) & PackedMonomial::single_guard_mask(4),
            0
        );
        assert_eq!(
            vector(&left.mul(&right).expect("fits u32")),
            vec![8192, 0, 0, 0]
        );
        let dual = PackedMonomial::new(&[255; 8]);
        assert_eq!(vector(&dual.mul(&dual).expect("fits u32")), vec![510; 8]);
        let narrow = PackedMonomial::new(&[31; 14]);
        assert_eq!(
            vector(&narrow.mul(&narrow).expect("fits u32")),
            vec![62; 14]
        );
        let maximum = PackedMonomial::new(&[u32::MAX]);
        assert_eq!(maximum.mul(&PackedMonomial::new(&[1])), None);
        let zero_sum = maximum.mul(&PackedMonomial::new(&[0])).expect("zero sum");
        assert_eq!(vector(&zero_sum), vec![u32::MAX]);
        let mixed = PackedMonomial::new(&[u32::MAX, 0]);
        assert_eq!(mixed.mul(&PackedMonomial::new(&[1, 0])), None);
        let carried = mixed.mul(&PackedMonomial::new(&[0, 1])).expect("no carry");
        assert_eq!(vector(&carried), vec![u32::MAX, 1]);
        let padded = PackedMonomial::new(&[1, 2])
            .mul(&PackedMonomial::new(&[3]))
            .expect("product");
        assert_eq!(vector(&padded), vec![4, 2]);
    }

    #[test]
    fn exact_division_subtracts_exponents() {
        let dividend = PackedMonomial::new(&[4, 6, 2]);
        let divisor = PackedMonomial::new(&[2, 3, 1]);
        assert_eq!(
            vector(&dividend.div_exact(&divisor).expect("exact")),
            vec![2, 3, 1]
        );
        assert_eq!(dividend.div_exact(&PackedMonomial::new(&[5, 3, 1])), None);
        assert_eq!(
            dividend,
            dividend
                .div_exact(&PackedMonomial::zero(3))
                .expect("monomial one divides")
        );
        let wide = PackedMonomial::new(&[8192, 4, 0, 0]);
        let quotient = wide
            .div_exact(&PackedMonomial::new(&[2, 1, 0, 0]))
            .expect("exact");
        assert_eq!(vector(&quotient), vec![8190, 3, 0, 0]);
        assert!(quotient.single_key().is_some());
        assert_eq!(wide.div_exact(&PackedMonomial::new(&[9000, 1, 0, 0])), None);
        let padded = PackedMonomial::new(&[2, 3])
            .div_exact(&PackedMonomial::new(&[1]))
            .expect("padded");
        assert_eq!(vector(&padded), vec![1, 3]);
        assert_eq!(
            PackedMonomial::new(&[2]).div_exact(&PackedMonomial::new(&[0, 1])),
            None
        );
    }

    #[test]
    fn lex_and_graded_lex_orders_agree_with_lane_significance() {
        let first = PackedMonomial::new(&[1, 2, 3, 4]);
        let second = PackedMonomial::new(&[1, 2, 3, 5]);
        let third = PackedMonomial::new(&[2, 0, 0, 0]);
        assert!(first < second && second < third);
        assert!(single(&first) < single(&second) && single(&second) < single(&third));
        assert!(PackedMonomial::new(&[1, 0]) < PackedMonomial::new(&[1, 0, 0]));
        let two_zero = PackedMonomial::new(&[2, 0]);
        assert_eq!(
            two_zero.cmp_grlex(&PackedMonomial::new(&[1, 1])),
            Ordering::Greater
        );
        assert_eq!(
            PackedMonomial::new(&[0, 2]).cmp_grlex(&two_zero),
            Ordering::Less
        );
        assert_eq!(
            PackedMonomial::new(&[0, 0, 2]).cmp_grlex(&two_zero),
            Ordering::Less
        );
        assert_eq!(
            PackedMonomial::new(&[0, 2]).cmp_grlex(&PackedMonomial::new(&[1, 0, 0])),
            Ordering::Greater
        );
    }

    #[test]
    fn equal_vectors_share_one_canonical_representation() {
        let mut set = HashSet::new();
        set.insert(PackedMonomial::new(&[1, 2, 3, 4]));
        set.insert(PackedMonomial::zero(4));
        set.insert(PackedMonomial::new(&[0, 0, 0, 0]));
        set.insert(
            PackedMonomial::zero(4)
                .mul(&PackedMonomial::new(&[1, 2, 3, 4]))
                .expect("product"),
        );
        assert_eq!(set.len(), 2);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn exponent_index_must_be_in_bounds() {
        let _ = PackedMonomial::new(&[1]).exponent(1);
    }
}
