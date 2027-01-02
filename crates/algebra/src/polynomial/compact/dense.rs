//! Mixed-radix indexing for exact integer products. Both dense kernels emit
//! descending lexicographic streams, so neither needs a final monomial sort.

use rayon::prelude::*;

use super::{
    PackedMonomial, PolynomialError, Term,
    accumulator::{Accumulator, I256, Widening},
    ntt_mul,
    small_int::gcd_u64,
};

const INLINE_ARITY: usize = 8;
const MAX_INNER: usize = 1 << 16;
const MAX_OUTER: usize = 1 << 16;
const MAX_BLOCK_PAIRS: usize = 1 << 20;

/// The shorter operand supplies at most one summand per row and output key.
/// Decline the dense path without allocating a grid for sparse inputs.
pub(super) fn multiply(
    left: &[Term],
    right: &[Term],
    arity: usize,
    bits: u64,
    max_factor_bits: u64,
) -> Result<Option<Vec<Term>>, PolynomialError> {
    let pairs = left.len().saturating_mul(right.len());
    if arity == 0 || left.len() < 32 || pairs < 16_384 {
        return Ok(None);
    }
    let Some(grid) = Grid::new(left, right, arity) else {
        return Ok(None);
    };
    symrs_core::check_cancelled()?;
    // The true Kronecker degree can be below the corner of the bounding
    // box. Only the leading terms are needed to bound the convolution.
    let size = grid.index(&left[0].monomial) + grid.index(&right[0].monomial) + 1;
    // An oversized multivariate box can contain a small degree simplex.
    // Let the heap check its own work and support bounds before running.
    if size > pairs.saturating_mul(8)
        || (arity > 2 && size - 1 > ntt_mul::MAX_LEN && pairs > ntt_mul::MAX_DIRECT_PAIRS)
    {
        return Ok(None);
    }
    if let Some(plan) = ntt_mul::Plan::new(size, bits, pairs)? {
        return Ok(Some(plan.multiply(
            left,
            right,
            |m| grid.index(m),
            grid.unpacker(),
        )?));
    }
    let Some(width) = grid.slice_width(pairs) else {
        return Ok(None);
    };
    Ok(match bits {
        0..=62 => grid.sliced::<i64>(left, right, width),
        63..=126 if max_factor_bits <= 63 => grid.sliced::<Widening>(left, right, width),
        63..=126 => grid.sliced::<i128>(left, right, width),
        127..=254 => grid.sliced::<I256>(left, right, width),
        _ => None,
    })
}

// All input exponents along an axis may lie on the same arithmetic
// progression. Packing the progression index preserves lex order and
// addition: the output origin is twice the common input origin.
#[derive(Clone, Copy)]
struct Axis {
    origin: u32,
    step: u32,
}

impl Axis {
    fn include(&mut self, e: u32) {
        if self.step != 1 && self.origin != e {
            self.step = gcd_u64(u64::from(self.step), u64::from(e.abs_diff(self.origin))) as u32;
        }
        self.origin = self.origin.min(e);
    }
}

struct Grid {
    radices: Vec<usize>,
    size: usize,
    degree_unit: Option<u64>,
    axes: Vec<Axis>,
}

impl Grid {
    fn new(left: &[Term], right: &[Term], arity: usize) -> Option<Self> {
        let mut unit = 0;
        let mut axes = left[0]
            .monomial
            .exponents()
            .map(|origin| Axis { origin, step: 0 })
            .collect::<Vec<_>>();
        let mut bounds = |terms: &[Term]| {
            let mut degrees = vec![0u32; arity];
            let mut maximum = 0;
            for term in terms {
                let mut total = 0;
                for ((degree, axis), e) in degrees
                    .iter_mut()
                    .zip(&mut axes)
                    .zip(term.monomial.exponents())
                {
                    *degree = (*degree).max(e);
                    axis.include(e);
                    total += u64::from(e);
                }
                maximum = maximum.max(total);
                if unit != 1 {
                    unit = gcd_u64(unit, total);
                }
            }
            (degrees, maximum)
        };
        let (a, a_total) = bounds(left);
        let (b, b_total) = bounds(right);
        let mut radices = Vec::with_capacity(arity);
        for ((x, y), axis) in a.into_iter().zip(b).zip(&mut axes) {
            // Reject overflow in the original coordinates before compression.
            let maximum = x.checked_add(y)?;
            axis.step = axis.step.max(1);
            let span = (maximum - 2 * axis.origin) / axis.step;
            radices.push((span as usize).checked_add(1)?);
        }

        // With the prefix fixed, total degree orders the last exponent.
        // For homogeneous degree d plus a constant this needs just 3 slots,
        // not 2d+1. The last digit then encodes totals, not an axis.
        let last = radices.last_mut()?;
        let degree_unit = if unit > 1 && (a_total + b_total) / unit < (*last - 1) as u64 {
            *last = ((a_total + b_total) / unit) as usize + 1;
            axes.pop();
            Some(unit)
        } else {
            None
        };
        if axes.iter().all(|a| a.origin == 0 && a.step == 1) {
            axes.clear();
        }
        let size = radices
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)?;
        Some(Self {
            radices,
            size,
            degree_unit,
            axes,
        })
    }

    fn index(&self, monomial: &PackedMonomial) -> usize {
        let mut key = 0;
        let mut total = 0;
        for (i, (e, &radix)) in monomial.exponents().zip(&self.radices).enumerate() {
            total += u64::from(e);
            let digit = if let Some(unit) = self.degree_unit
                && i + 1 == self.radices.len()
            {
                (total / unit) as usize
            } else if let Some(axis) = self.axes.get(i) {
                ((e - axis.origin) / axis.step) as usize
            } else {
                e as usize
            };
            key = key * radix + digit;
        }
        key
    }

    // One scratch buffer per slice or Rayon chunk, not per output monomial.
    fn unpacker(&self) -> impl FnMut(usize) -> PackedMonomial + Clone + '_ {
        let arity = self.radices.len();
        let plain = self.axes.is_empty() && self.degree_unit.is_none();
        let mut row = None;
        let mut inline = [0; INLINE_ARITY];
        let mut wide = (arity > INLINE_ARITY).then(|| vec![0; arity]);
        move |index| {
            if plain && arity == 1 {
                return PackedMonomial::from_single_key(index as u64, 1);
            }
            // Along a row only the last lane changes. Reuse its high key when
            // emitting a dense run, including runs with cancelled terms.
            if let Some((lo, hi, word)) = row
                && (lo..=hi).contains(&index)
            {
                return PackedMonomial::from_single_key(word - (hi - index) as u64, arity);
            }
            let mut key = index;
            let exponents = &mut wide.as_deref_mut().unwrap_or(&mut inline)[..arity];
            for (e, &radix) in exponents.iter_mut().zip(&self.radices).rev() {
                *e = (key % radix) as u32;
                key /= radix;
            }
            for (e, axis) in exponents.iter_mut().zip(&self.axes) {
                *e = 2 * axis.origin + *e * axis.step;
            }
            if let Some(unit) = self.degree_unit {
                let (last, prefix) = exponents.split_last_mut().expect("nonempty grid");
                let degree = prefix.iter().copied().map(u64::from).sum::<u64>();
                *last = (u64::from(*last) * unit - degree) as u32;
            }
            let monomial = PackedMonomial::new(exponents);
            if plain {
                let start = index - exponents[arity - 1] as usize;
                row = monomial.single_key().map(|word| (start, index, word));
            }
            monomial
        }
    }

    fn slice_width(&self, pairs: usize) -> Option<usize> {
        // Each split must be between digits so index addition cannot carry
        // across a slice boundary. Keep big jobs divisible among workers.
        let mut width = 1;
        for &radix in self.radices.iter().rev() {
            let next = width * radix;
            if next > MAX_INNER || (width > 1 && pairs >= 131_072 && self.size / next < 8) {
                break;
            }
            width = next;
        }
        (width > 1 && self.size / width <= MAX_OUTER).then_some(width)
    }

    fn sliced<A: Accumulator + Default>(
        &self,
        left: &[Term],
        right: &[Term],
        width: usize,
    ) -> Option<Vec<Term>> {
        let a = self.blocks::<A>(left, width);
        let b = (!std::ptr::eq(left, right)).then(|| self.blocks::<A>(right, width));
        let b = b.as_deref().unwrap_or(&a);
        let work = left.len().saturating_mul(right.len());
        // Each descriptor should amortize its scheduling cost over several
        // products. Bound both the descriptor array and the per-worker sums.
        if a.len().saturating_mul(b.len()) > MAX_BLOCK_PAIRS.min(work / 8) {
            return None;
        }
        let mut slices = vec![Vec::new(); self.size / width];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                slices[x.outer + y.outer].push((i as u32, j as u32));
            }
        }
        let emit = |sums: &mut Vec<A>, (outer, pairs): (usize, Vec<(u32, u32)>)| {
            if pairs.is_empty() {
                return Vec::new();
            }
            sums.resize_with(width, A::default);
            let mut lo = width;
            let mut hi = 0;
            for (i, j) in pairs {
                let x = &a[i as usize].terms;
                let y = &b[j as usize].terms;
                lo = lo.min(x[x.len() - 1].0 + y[y.len() - 1].0);
                hi = hi.max(x[0].0 + y[0].0);
                for (u, c) in x {
                    let row = &mut sums[*u..];
                    for (v, d) in y {
                        row[*v].add_product(c, d);
                    }
                }
            }
            let mut result = Vec::new();
            let mut unpack = self.unpacker();
            for offset in (lo..=hi).rev() {
                let sum = sums[offset].take();
                if sum != A::Sum::default() {
                    result.push(Term {
                        monomial: unpack(outer * width + offset),
                        coefficient: A::finish(sum),
                    });
                }
            }
            result
        };
        if work < 131_072 || slices.len() == 1 || rayon::current_num_threads() == 1 {
            let mut sums = Vec::new();
            return Some(
                slices
                    .into_iter()
                    .enumerate()
                    .rev()
                    .flat_map(|slice| emit(&mut sums, slice))
                    .collect(),
            );
        }
        let grain = (slices.len() / (32 * rayon::current_num_threads())).clamp(1, 32);
        Some(
            slices
                .into_par_iter()
                .enumerate()
                .rev()
                .with_min_len(grain)
                .map_init(Vec::new, emit)
                .flatten_iter()
                .collect(),
        )
    }

    fn blocks<A: Accumulator>(&self, terms: &[Term], width: usize) -> Vec<Block<A::Factor>> {
        let mut blocks: Vec<Block<A::Factor>> = Vec::new();
        for term in terms {
            let key = self.index(&term.monomial);
            let outer = key / width;
            if blocks.last().is_none_or(|block| block.outer != outer) {
                blocks.push(Block {
                    outer,
                    terms: Vec::new(),
                });
            }
            blocks
                .last_mut()
                .expect("term has a block")
                .terms
                .push((key % width, A::pack(&term.coefficient)));
        }
        blocks
    }
}

struct Block<C> {
    outer: usize,
    terms: Vec<(usize, C)>,
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use super::*;
    use crate::polynomial::{CompactPoly, PolynomialError, SmallInt, Symbol, packed_heap};

    // A small product of (1 + x + x² + x³) and a linear form in the
    // remaining variables. Alternating the signs cancels odd powers of x.
    fn operand(arity: usize, bits: u32, alternating: bool) -> Vec<Term> {
        let magnitude = BigInt::from(1) << (bits - 1);
        let mut terms = Vec::new();
        for power in (0..4u32).rev() {
            for axis in (1..=arity).rev() {
                let mut exponents = vec![0; arity];
                exponents[0] = power;
                if axis > 1 {
                    exponents[arity - axis + 1] = 1;
                }
                let coefficient = if alternating && !power.is_multiple_of(2) {
                    -&magnitude
                } else {
                    magnitude.clone()
                };
                terms.push(Term {
                    monomial: PackedMonomial::new(&exponents),
                    coefficient: SmallInt::from(coefficient),
                });
            }
        }
        terms
    }

    fn compare(arity: usize, a: u32, b: u32) {
        let left = operand(arity, a, false);
        let right = operand(arity, b, true);
        let bits = u64::from(a + b + left.len().next_power_of_two().ilog2() + 1);
        let grid = Grid::new(&left, &right, arity).unwrap();
        // These operands are below the dense threshold: the oracle is the
        // chained heap, with the same signed bounds but independent indexing.
        let expected = packed_heap::multiply(&left, &right, arity)
            .unwrap()
            .unwrap();
        assert!(
            expected
                .iter()
                .all(|t| t.monomial.exponent(0).is_multiple_of(2))
        );
        let width = if arity <= 2 {
            grid.size
        } else {
            grid.size / grid.radices[0]
        };
        let sliced = match bits {
            0..=62 => grid.sliced::<i64>(&left, &right, width),
            63..=126 => grid.sliced::<i128>(&left, &right, width),
            _ => grid.sliced::<I256>(&left, &right, width),
        };
        assert_eq!(sliced.unwrap(), expected);
        let size = grid.index(&left[0].monomial) + grid.index(&right[0].monomial) + 1;
        let plan = ntt_mul::Plan::new(size, bits, usize::MAX).unwrap().unwrap();
        let ntt = plan
            .multiply(&left, &right, |m| grid.index(m), grid.unpacker())
            .unwrap();
        assert_eq!(ntt, expected);
    }

    #[test]
    fn dense_kernels_match_heap_on_signed_multivariate_products() {
        for arity in 1..=INLINE_ARITY + 1 {
            compare(arity, 4, 15);
        }
        for bits in [
            60u32, 61, 62, 63, 122, 123, 124, 126, 127, 183, 184, 185, 245, 246, 247, 254,
        ] {
            // Twelve rows require four multiplicity bits plus a sign.
            compare(3, bits - 10, 5);
        }
        compare(4, 64, 64);
        compare(5, 120, 113);
    }
    #[test]
    fn dense_boolean_cubes_use_dynamic_unpacking_above_eight_variables() {
        for arity in [9, 10] {
            let p = CompactPoly {
                variables: (0..arity)
                    .map(|i| Symbol::new(format!("x{i:02}")))
                    .collect(),
                terms: (0..1usize << arity)
                    .rev()
                    .map(|mask| {
                        let powers: Vec<_> = (0..arity)
                            .rev()
                            .map(|bit| ((mask >> bit) & 1) as u32)
                            .collect();
                        Term {
                            monomial: PackedMonomial::new(&powers),
                            coefficient: SmallInt::from(1),
                        }
                    })
                    .collect(),
            };
            let square = multiply(&p.terms, &p.terms, arity, 13, 1)
                .unwrap()
                .expect("dense Boolean cube");
            assert_eq!(square.len(), 3usize.pow(arity as u32));
            assert_eq!(square, p.mul(&p).unwrap().terms);
            assert!(
                square
                    .windows(2)
                    .all(|pair| pair[0].monomial > pair[1].monomial)
            );
            for term in square {
                let mixed = term.monomial.exponents().filter(|&e| e == 1).count();
                assert_eq!(term.coefficient.as_i64(), Some(1 << mixed));
            }
        }
    }

    fn six_variable_linear() -> CompactPoly {
        CompactPoly {
            variables: ["a", "b", "c", "d", "f", "g"].map(Symbol::new).to_vec(),
            terms: (0..6)
                .map(|i| {
                    let mut e = [0; 6];
                    e[i] = 1;
                    Term {
                        monomial: PackedMonomial::new(&e),
                        coefficient: SmallInt::from(1),
                    }
                })
                .collect(),
        }
    }

    #[test]
    fn graded_slices_cancel_in_lex_order_in_one_and_four_threads() {
        let linear = six_variable_linear();
        let power = linear.pow(6).unwrap().scale(&SmallInt::from(1 << 32));
        let one = CompactPoly::constant(linear.variables, SmallInt::from(1));
        let a = power.add(&one);
        let b = power.sub(&one);
        let grid = Grid::new(&a.terms, &b.terms, 6).unwrap();
        assert_eq!(grid.size, 13usize.pow(5) * 3);
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| multiply(&a.terms, &b.terms, 6, 100, 42).unwrap().unwrap())
        };
        let actual = run(4);
        assert_eq!(actual, run(1));
        assert_eq!(actual, a.mul(&b).unwrap().terms);
        assert_eq!(actual.len(), 6188 + 1);
        assert_eq!(actual[0].coefficient.to_bigint(), BigInt::from(1) << 64u32);
        assert_eq!(actual.last().unwrap().coefficient.as_i64(), Some(-1));
        assert!(actual.windows(2).all(|p| p[0].monomial > p[1].monomial));
        assert!(
            actual[..6188]
                .iter()
                .all(|t| t.monomial.total_degree() == 12)
        );
    }

    #[test]
    fn oversized_graded_box_defers_to_bounded_heap() {
        let linear = six_variable_linear();
        let one = CompactPoly::constant(linear.variables.clone(), SmallInt::from(1));
        let p = linear.pow(14).unwrap().add(&one);
        assert_eq!(p.term_count(), 11_629);
        assert!(multiply(&p.terms, &p.terms, 6, 90, 37).unwrap().is_none());

        // Same small simplex, but direct multi-limb work is too costly.
        let wide = p.scale(&SmallInt::from(1 << 42));
        assert!(matches!(
            wide.mul(&wide),
            Err(PolynomialError::ResourceLimit(_))
        ));

        // Even bounded output cannot justify nearly three billion products.
        let full = linear.add(&one).pow(15).unwrap();
        assert_eq!(full.term_count(), 54_264);
        assert!(matches!(
            full.mul(&full),
            Err(PolynomialError::ResourceLimit(_))
        ));
    }

    #[test]
    #[ignore = "release-only single-thread NTT/direct crossover"]
    fn compact_product_timings_crossover() {
        use std::{hint::black_box, time::Instant};

        let degree = 512u32;
        for step in [1, 2, 3, 4, 6, 8] {
            let operand = |seed: u32| {
                (0..=degree)
                    .rev()
                    .filter(|&i| i == degree || i == 1 || i.is_multiple_of(step))
                    .map(|i| Term {
                        monomial: PackedMonomial::new(&[i]),
                        coefficient: SmallInt::from(i64::from((i * seed) % 127 + 1)),
                    })
                    .collect::<Vec<_>>()
            };
            let a = operand(31);
            let b = operand(73);
            let grid = Grid::new(&a, &b, 1).unwrap();
            let direct = || grid.sliced::<i64>(&a, &b, grid.size).unwrap();
            let transform = || {
                ntt_mul::Plan::new(grid.size, 25, usize::MAX)
                    .unwrap()
                    .unwrap()
                    .multiply(&a, &b, |m| grid.index(m), grid.unpacker())
                    .unwrap()
            };
            assert_eq!(direct(), transform());
            let median = |run: &dyn Fn() -> Vec<Term>| {
                let mut samples = [0; 7];
                for sample in &mut samples {
                    let start = Instant::now();
                    for _ in 0..32 {
                        black_box(run());
                    }
                    *sample = start.elapsed().as_nanos() / 32;
                }
                samples.sort_unstable();
                samples[3]
            };
            eprintln!(
                "terms={} pairs={} sliced={} ns ntt={} ns",
                a.len(),
                a.len() * b.len(),
                median(&direct),
                median(&transform)
            );
        }
    }

    #[test]
    fn translated_progressions_use_their_intrinsic_grid() {
        for arity in [1, 2, 6] {
            let n = 16_384u32;
            let p = CompactPoly {
                variables: (0..arity).map(|i| Symbol::new(format!("x{i}"))).collect(),
                terms: (0..n)
                    .rev()
                    .map(|i| {
                        let mut e = vec![1; arity];
                        e[0] = 1_025 * i + 1;
                        Term {
                            monomial: PackedMonomial::new(&e),
                            coefficient: SmallInt::from(1),
                        }
                    })
                    .collect(),
            };
            let grid = Grid::new(&p.terms, &p.terms, arity).unwrap();
            assert_eq!(grid.size, (2 * n - 1) as usize);
            let product = p.mul(&p).unwrap();
            assert_eq!(product.term_count(), grid.size);
            for (i, term) in product.terms.iter().rev().enumerate() {
                let k = i as u32;
                assert_eq!(term.monomial.exponent(0), 1_025 * k + 2);
                assert!(term.monomial.exponents().skip(1).all(|e| e == 2));
                assert_eq!(
                    term.coefficient.as_i64(),
                    Some(i64::from(n - (n - 1).abs_diff(k)))
                );
            }
        }
    }

    #[test]
    fn oversized_dense_work_is_not_restarted_on_the_quadratic_heap() {
        // Perturbing one exponent breaks the progression. The grid exceeds the
        // transform workspace and direct fallback would do 2^28 MACs.
        for arity in [1, 2, 6] {
            let p = CompactPoly {
                variables: (0..arity).map(|i| Symbol::new(format!("x{i}"))).collect(),
                terms: (0..16_384u32)
                    .rev()
                    .map(|i| {
                        let mut exponents = vec![1; arity];
                        exponents[0] = 1_025 * i + 1 + u32::from(i == 1);
                        Term {
                            monomial: PackedMonomial::new(&exponents),
                            coefficient: SmallInt::from(1),
                        }
                    })
                    .collect(),
            };
            assert!(matches!(p.mul(&p), Err(PolynomialError::ResourceLimit(_))));
        }
    }

    #[test]
    fn sparse_overflow_is_preserved_and_wide_dense_products_use_ntt() {
        let polynomial = CompactPoly {
            variables: vec![Symbol::new("x")],
            terms: (1..=160)
                .rev()
                .map(|i| Term {
                    monomial: PackedMonomial::new(&[i * 20_000_000]),
                    coefficient: SmallInt::from(1),
                })
                .collect(),
        };
        let a = &polynomial.terms;
        assert!(multiply(a, a, 1, 12, 1).unwrap().is_none());
        assert_eq!(
            polynomial.mul(&polynomial),
            Err(PolynomialError::ExponentOverflow)
        );
        let mut wide = polynomial;
        for (i, term) in wide.terms.iter_mut().rev().enumerate() {
            term.monomial = PackedMonomial::new(&[i as u32]);
            term.coefficient = SmallInt::from(BigInt::from(-1) << 130u32);
        }
        assert!(
            multiply(&wide.terms, &wide.terms, 1, 271, 131)
                .unwrap()
                .is_some()
        );
        let product = wide.mul(&wide).unwrap();
        assert_eq!(
            product.terms[159].coefficient.to_bigint(),
            BigInt::from(160) << 260u32
        );
    }
}
