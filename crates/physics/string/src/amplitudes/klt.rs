//! Exact momentum kernels, color-order relations, and KLT double copies.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;
use symrs_core::{ExactConstant, Expr, ExprError};
use thiserror::Error;

pub use super::form_factors::{FormFactorSeries, veneziano, virasoro_shapiro};

/// Invalid external kinematics, orderings, or amplitude data.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum KltError {
    #[error("expected at least three external legs, got {0}")]
    TooFewLegs(usize),
    #[error("leg {leg} is outside 0..{leg_count}")]
    LegOutOfRange { leg: usize, leg_count: usize },
    #[error("leg {0} appears more than once in an ordering")]
    DuplicateLeg(usize),
    #[error("expected ordering of length {expected}, got {actual}")]
    WrongOrderLength { expected: usize, actual: usize },
    #[error("the two kernel orderings must permute the same legs")]
    IncompatibleKernelOrders,
    #[error("Mandelstam row {row} has length {actual}, expected {expected}")]
    WrongMatrixRowLength {
        row: usize,
        expected: usize,
        actual: usize,
    },
    #[error("massless Mandelstam diagonal at leg {0} is nonzero")]
    NonzeroDiagonal(usize),
    #[error("Mandelstam entries ({left}, {right}) and ({right}, {left}) disagree")]
    NonSymmetric { left: usize, right: usize },
    #[error("Mandelstam row {0} violates massless momentum conservation")]
    NonConserving(usize),
    #[error("expected data for {expected} legs, got {actual}")]
    LegCountMismatch { expected: usize, actual: usize },
    #[error("missing partial amplitude for cyclic ordering {0:?}")]
    MissingAmplitude(Vec<usize>),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Exact massless all-outgoing invariants `s_ij = 2 p_i · p_j` at zero-based legs.
///
/// This represents kinematic data satisfying the linear conditions only;
/// it does not impose Gram constraints for a particular spacetime dimension.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mandelstam {
    entries: Vec<Vec<BigRational>>,
}

impl Mandelstam {
    /// Validates a square symmetric matrix with zero diagonal and zero row sums.
    pub fn new(entries: Vec<Vec<BigRational>>) -> Result<Self, KltError> {
        let leg_count = entries.len();
        validate_leg_count(leg_count)?;
        for (row, entries) in entries.iter().enumerate() {
            if entries.len() != leg_count {
                return Err(KltError::WrongMatrixRowLength {
                    row,
                    expected: leg_count,
                    actual: entries.len(),
                });
            }
        }
        for (left, row) in entries.iter().enumerate() {
            if !row[left].is_zero() {
                return Err(KltError::NonzeroDiagonal(left));
            }
            for (right, value) in row.iter().enumerate().skip(left + 1) {
                if value != &entries[right][left] {
                    return Err(KltError::NonSymmetric { left, right });
                }
            }
            if !row.iter().sum::<BigRational>().is_zero() {
                return Err(KltError::NonConserving(left));
            }
        }
        Ok(Self { entries })
    }

    /// Returns the number of external legs.
    pub fn leg_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns the invariant, or `None` if either leg is out of bounds.
    pub fn invariant(&self, left: usize, right: usize) -> Option<&BigRational> {
        self.entries.get(left)?.get(right)
    }

    pub(super) fn invariant_at(&self, left: usize, right: usize) -> &BigRational {
        &self.entries[left][right]
    }
}

/// The momentum kernel for two permutations of the same (possibly empty) set.
///
/// In the prefix convention, the factor for leg `i` is `s_{pivot,i}` plus
/// `s_{j,i}` for each `j` preceding `i` in **both** orders.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MomentumKernel {
    pivot: usize,
    left: Vec<usize>,
    right_positions: Vec<usize>,
}

impl MomentumKernel {
    /// Uses zero-based leg labels. Neither ordering may include the pivot.
    pub fn new(
        leg_count: usize,
        pivot: usize,
        left: &[usize],
        right: &[usize],
    ) -> Result<Self, KltError> {
        validate_leg_count(leg_count)?;
        let left_positions = order_positions(leg_count, left.iter().copied())?;
        let right_positions = order_positions(leg_count, right.iter().copied())?;
        validate_leg(leg_count, pivot)?;
        if left_positions[pivot] != 0 || right_positions[pivot] != 0 {
            return Err(KltError::DuplicateLeg(pivot));
        }
        if left_positions
            .iter()
            .zip(&right_positions)
            .any(|(&l, &r)| (l == 0) != (r == 0))
        {
            return Err(KltError::IncompatibleKernelOrders);
        }
        Ok(Self {
            pivot,
            left: left.to_vec(),
            right_positions,
        })
    }

    /// Evaluates the field-theory product exactly at rational kinematics.
    pub fn evaluate(&self, kinematics: &Mandelstam) -> Result<BigRational, KltError> {
        require_leg_count(self.right_positions.len(), kinematics.leg_count())?;
        Ok(field_kernel(
            kinematics,
            self.pivot,
            &self.left,
            &self.right_positions,
        ))
    }

    /// Builds the exact field-theory product; the callback receives `i < j`.
    pub fn symbolic(&self, invariant: impl FnMut(usize, usize) -> Expr) -> Expr {
        symbolic_kernel(
            self.pivot,
            &self.left,
            &self.right_positions,
            None,
            invariant,
        )
    }

    /// Replaces each linear factor `x` by `sin(π α′ x)/(π α′)` without truncation.
    ///
    /// Passing exact zero for `alpha_prime` returns the continuous field-theory
    /// limit. For symbolic nonzero `alpha_prime`, the expression retains the
    /// denominator condition. The invariant callback receives `i < j`.
    pub fn string_symbolic(
        &self,
        alpha_prime: &Expr,
        invariant: impl FnMut(usize, usize) -> Expr,
    ) -> Result<Expr, KltError> {
        let normalization = sine_normalization(alpha_prime)?;
        Ok(symbolic_kernel(
            self.pivot,
            &self.left,
            &self.right_positions,
            normalization.as_ref(),
            invariant,
        ))
    }
}

/// Sparse color-ordered amplitudes. Rotations denote the same partial amplitude;
/// reflection and other permutations are not identified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColorOrderedAmplitudes<T = BigRational> {
    leg_count: usize,
    values: BTreeMap<Vec<usize>, T>,
}

impl<T> ColorOrderedAmplitudes<T> {
    /// Creates an empty table for the given multiplicity.
    pub fn new(leg_count: usize) -> Result<Self, KltError> {
        validate_leg_count(leg_count)?;
        Ok(Self {
            leg_count,
            values: BTreeMap::new(),
        })
    }

    /// Inserts a complete ordering, returning its previous value if present.
    pub fn insert(&mut self, order: &[usize], value: T) -> Result<Option<T>, KltError> {
        self.validate_order(order)?;
        Ok(self.values.insert(cyclic_key(order), value))
    }

    /// Retrieves a complete ordering. An absent amplitude is not assumed zero.
    pub fn get(&self, order: &[usize]) -> Result<&T, KltError> {
        self.validate_order(order)?;
        self.lookup(order)
    }

    fn validate_order(&self, order: &[usize]) -> Result<(), KltError> {
        if order.len() != self.leg_count {
            return Err(KltError::WrongOrderLength {
                expected: self.leg_count,
                actual: order.len(),
            });
        }
        order_positions(self.leg_count, order.iter().copied())?;
        Ok(())
    }

    fn lookup(&self, order: &[usize]) -> Result<&T, KltError> {
        let key = cyclic_key(order);
        self.values.get(&key).ok_or(KltError::MissingAmplitude(key))
    }
}

/// Three fixed legs in the KLT product; all other legs are permuted.
/// The two amplitude bases have orders `(pivot, perm, a, b)` and
/// `(pivot, perm, b, a)`, respectively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KltBasis {
    leg_count: usize,
    pivot: usize,
    tail: [usize; 2],
    interior: Vec<usize>,
}

impl KltBasis {
    /// Chooses the pivot and the last two legs in the left amplitude basis.
    pub fn new(leg_count: usize, pivot: usize, tail: [usize; 2]) -> Result<Self, KltError> {
        validate_leg_count(leg_count)?;
        let fixed = order_positions(leg_count, [pivot, tail[0], tail[1]])?;
        let interior = (0..leg_count).filter(|&leg| fixed[leg] == 0).collect();
        Ok(Self {
            leg_count,
            pivot,
            tail,
            interior,
        })
    }

    /// Chooses `(0, n-2, n-1)` as the fixed legs.
    pub fn standard(leg_count: usize) -> Result<Self, KltError> {
        validate_leg_count(leg_count)?;
        Self::new(leg_count, 0, [leg_count - 2, leg_count - 1])
    }

    /// Evaluates `sum_{α,β} A_L(p,α,a,b) S[α|β]_p A_R(p,β,b,a)`.
    /// The product is stripped of coupling constants and overall phase.
    pub fn klt_amplitude(
        &self,
        kinematics: &Mandelstam,
        left: &ColorOrderedAmplitudes,
        right: &ColorOrderedAmplitudes,
    ) -> Result<BigRational, KltError> {
        require_leg_count(self.leg_count, kinematics.leg_count())?;
        self.contract(
            left,
            right,
            |left_value, right_value, left_order, right_positions| {
                left_value
                    * right_value
                    * field_kernel(kinematics, self.pivot, left_order, right_positions)
            },
            |terms| terms.into_iter().sum(),
        )
    }

    /// Contracts exact open-string partial amplitudes with the full sine kernel.
    ///
    /// The invariant callback receives `i < j` and may be called in parallel.
    /// The normalization and ordering are those of [`Self::klt_amplitude`].
    /// At `alpha_prime = 0` only the kernel is specialized; to take the limit
    /// of the complete product, supply the limiting partial amplitudes as well.
    pub fn string_klt_amplitude(
        &self,
        alpha_prime: &Expr,
        invariant: impl Fn(usize, usize) -> Expr + Sync,
        left: &ColorOrderedAmplitudes<Expr>,
        right: &ColorOrderedAmplitudes<Expr>,
    ) -> Result<Expr, KltError> {
        let normalization = sine_normalization(alpha_prime)?;
        self.contract(
            left,
            right,
            |left_value, right_value, left_order, right_positions| {
                Expr::mul([
                    left_value.clone(),
                    right_value.clone(),
                    symbolic_kernel(
                        self.pivot,
                        left_order,
                        right_positions,
                        normalization.as_ref(),
                        &invariant,
                    ),
                ])
            },
            Expr::add,
        )
    }
}

/// Returns the fundamental BCJ residual, which is exactly zero for the identity.
///
/// For `fixed = [a, ..., b]` and moving leg `m`, sums amplitudes with `m`
/// inserted immediately after each leg except `b`. Its weight is the sum of
/// `s_{m,j}` over the prefix through that insertion point.
pub fn fundamental_bcj_residual(
    kinematics: &Mandelstam,
    amplitudes: &ColorOrderedAmplitudes,
    moving: usize,
    fixed: &[usize],
) -> Result<BigRational, KltError> {
    require_leg_count(amplitudes.leg_count, kinematics.leg_count())?;
    let mut order = Vec::with_capacity(amplitudes.leg_count);
    order.extend_from_slice(fixed);
    order.push(moving);
    amplitudes.validate_order(&order)?;

    let mut weight = BigRational::zero();
    let mut residual = BigRational::zero();
    order[1..].rotate_right(1);
    for (i, &leg) in fixed[..fixed.len() - 1].iter().enumerate() {
        weight += kinematics.invariant_at(moving, leg);
        residual += &weight * amplitudes.lookup(&order)?;
        order.swap(i + 1, i + 2);
    }
    Ok(residual)
}

/// Returns the Kleiss–Kuijf residual for `A(a, α, b, β)`.
///
/// Subtracts `(-1)^|β|` times the sum over order-preserving shuffles of `α`
/// with the **reversal** of `β`, between endpoints `a` and `b`.
pub fn kleiss_kuijf_residual(
    amplitudes: &ColorOrderedAmplitudes,
    endpoints: [usize; 2],
    alpha: &[usize],
    beta: &[usize],
) -> Result<BigRational, KltError> {
    let [first, last] = endpoints;
    let mut order = Vec::with_capacity(amplitudes.leg_count);
    order.push(first);
    order.extend_from_slice(alpha);
    order.push(last);
    order.extend_from_slice(beta);
    let lhs = amplitudes.get(&order)?;

    order.truncate(1);
    let reversed_beta: Vec<_> = beta.iter().rev().copied().collect();
    let rhs = shuffle_sum(amplitudes, &mut order, last, alpha, &reversed_beta)?;
    Ok(if beta.len().is_multiple_of(2) {
        lhs - rhs
    } else {
        lhs + rhs
    })
}

impl KltBasis {
    fn contract<A: Sync, T: Send>(
        &self,
        left: &ColorOrderedAmplitudes<A>,
        right: &ColorOrderedAmplitudes<A>,
        term: impl Fn(&A, &A, &[usize], &[usize]) -> T + Sync,
        sum: impl Fn(Vec<T>) -> T + Sync,
    ) -> Result<T, KltError> {
        let left = self.basis_values(left, self.tail)?;
        let right = self.basis_values(right, [self.tail[1], self.tail[0]])?;
        let right: Vec<_> = right
            .into_iter()
            .map(|(order, value)| {
                let mut positions = vec![0; self.leg_count];
                for (idx, leg) in order.into_iter().enumerate() {
                    positions[leg] = idx + 1;
                }
                (positions, value)
            })
            .collect();
        let row = |(left_order, left_value): &(Vec<usize>, &A)| {
            sum(right
                .iter()
                .map(|(right_positions, right_value)| {
                    term(left_value, right_value, left_order, right_positions)
                })
                .collect())
        };
        let rows = if left.len() >= 24 {
            left.par_iter().map(row).collect()
        } else {
            left.iter().map(row).collect()
        };
        Ok(sum(rows))
    }

    fn basis_values<'a, T>(
        &self,
        amplitudes: &'a ColorOrderedAmplitudes<T>,
        tail: [usize; 2],
    ) -> Result<Vec<(Vec<usize>, &'a T)>, KltError> {
        require_leg_count(self.leg_count, amplitudes.leg_count)?;
        let mut order = Vec::with_capacity(self.leg_count);
        order.push(self.pivot);
        order.extend_from_slice(&self.interior);
        order.extend(tail);
        let end = self.leg_count - 2;
        let mut values = Vec::new();
        loop {
            let value = amplitudes.lookup(&order)?;
            values.push((order[1..end].to_vec(), value));
            if !next_permutation(&mut order[1..end]) {
                return Ok(values);
            }
        }
    }
}

fn field_kernel(
    kinematics: &Mandelstam,
    pivot: usize,
    left: &[usize],
    right_positions: &[usize],
) -> BigRational {
    kernel_factors(pivot, left, right_positions)
        .map(|factor| {
            factor
                .map(|(i, j)| kinematics.invariant_at(i, j))
                .sum::<BigRational>()
        })
        .fold(BigRational::one(), |product, factor| product * factor)
}

fn symbolic_kernel(
    pivot: usize,
    left: &[usize],
    right_positions: &[usize],
    normalization: Option<&(Expr, Expr)>,
    mut invariant: impl FnMut(usize, usize) -> Expr,
) -> Expr {
    Expr::mul(kernel_factors(pivot, left, right_positions).map(|factor| {
        let linear = Expr::add(factor.map(|(i, j)| invariant(i.min(j), i.max(j))));
        match normalization {
            Some((h, reciprocal)) if !linear.is_zero() => symrs::sin(h * linear) * reciprocal,
            _ => linear,
        }
    }))
}

fn sine_normalization(alpha_prime: &Expr) -> Result<Option<(Expr, Expr)>, ExprError> {
    if alpha_prime.is_zero() {
        return Ok(None);
    }
    let h = Expr::exact_constant(ExactConstant::Pi) * alpha_prime;
    let inverse = h.pow_i64(-1)?;
    Ok(Some((h, inverse)))
}

fn kernel_factors<'a>(
    pivot: usize,
    left: &'a [usize],
    right_positions: &'a [usize],
) -> impl Iterator<Item = impl Iterator<Item = (usize, usize)> + 'a> + 'a {
    left.iter().enumerate().map(move |(idx, &leg)| {
        std::iter::once((pivot, leg)).chain(
            left[..idx]
                .iter()
                .copied()
                .filter(move |&previous| right_positions[previous] < right_positions[leg])
                .map(move |previous| (previous, leg)),
        )
    })
}

fn shuffle_sum(
    amplitudes: &ColorOrderedAmplitudes,
    order: &mut Vec<usize>,
    last: usize,
    alpha: &[usize],
    beta: &[usize],
) -> Result<BigRational, KltError> {
    let prefix_len = order.len();
    match (alpha.split_first(), beta.split_first()) {
        (Some((&a, after_a)), Some((&b, after_b))) => {
            order.push(a);
            let first = shuffle_sum(amplitudes, order, last, after_a, beta)?;
            order[prefix_len] = b;
            let second = shuffle_sum(amplitudes, order, last, alpha, after_b)?;
            order.truncate(prefix_len);
            Ok(first + second)
        }
        _ => {
            order.extend_from_slice(alpha);
            order.extend_from_slice(beta);
            order.push(last);
            let value = amplitudes.lookup(order)?.clone();
            order.truncate(prefix_len);
            Ok(value)
        }
    }
}

fn next_permutation(legs: &mut [usize]) -> bool {
    let Some(pivot) = legs.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        return false;
    };
    let successor = pivot + legs[pivot + 1..].partition_point(|&leg| leg > legs[pivot]);
    legs.swap(pivot, successor);
    legs[pivot + 1..].reverse();
    true
}

fn cyclic_key(order: &[usize]) -> Vec<usize> {
    let pivot = order.iter().take_while(|&&leg| leg != 0).count();
    order[pivot..]
        .iter()
        .chain(&order[..pivot])
        .copied()
        .collect()
}

fn order_positions(
    leg_count: usize,
    order: impl IntoIterator<Item = usize>,
) -> Result<Vec<usize>, KltError> {
    let mut positions = vec![0; leg_count];
    for (position, leg) in order.into_iter().enumerate() {
        validate_leg(leg_count, leg)?;
        if positions[leg] != 0 {
            return Err(KltError::DuplicateLeg(leg));
        }
        positions[leg] = position + 1;
    }
    Ok(positions)
}

fn validate_leg_count(leg_count: usize) -> Result<(), KltError> {
    if leg_count < 3 {
        return Err(KltError::TooFewLegs(leg_count));
    }
    Ok(())
}

fn validate_leg(leg_count: usize, leg: usize) -> Result<(), KltError> {
    if leg >= leg_count {
        return Err(KltError::LegOutOfRange { leg, leg_count });
    }
    Ok(())
}

fn require_leg_count(expected: usize, actual: usize) -> Result<(), KltError> {
    if actual != expected {
        return Err(KltError::LegCountMismatch { expected, actual });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_point_kernel_preserves_common_prefix_order() {
        let (_, kinematics) = parke_taylor_point(5);
        let permutations: [&[usize]; 2] = [&[1, 2], &[2, 1]];
        let expected = [[36, 24], [24, 96]];
        for (i, &left) in permutations.iter().enumerate() {
            for (j, &right) in permutations.iter().enumerate() {
                let kernel = MomentumKernel::new(5, 0, left, right).unwrap();
                assert_eq!(kernel.evaluate(&kinematics).unwrap(), q(expected[i][j]));
            }
        }
    }

    #[test]
    fn string_kernel_is_an_exact_sine_product_with_a_field_limit() {
        let kernel = MomentumKernel::new(5, 0, &[1, 2], &[1, 2]).unwrap();
        let invariant = |i, j| {
            assert!(i < j);
            Expr::symbol(format!("s{i}{j}"))
        };
        let s01 = Expr::symbol("s01");
        let prefix_sum = Expr::symbol("s02") + Expr::symbol("s12");
        let alpha = Expr::symbol("alpha");
        let h = &alpha * Expr::exact_constant(ExactConstant::Pi);
        let field = &s01 * &prefix_sum;
        let sine = |x: Expr| symrs::sin(&h * x).div(&h).unwrap();
        assert_eq!(kernel.symbolic(invariant), field);
        assert_eq!(
            kernel.string_symbolic(&alpha, invariant).unwrap(),
            sine(s01) * sine(prefix_sum),
        );
        assert_eq!(
            kernel
                .string_symbolic(&Expr::integer(0), invariant)
                .unwrap(),
            field
        );
    }

    #[test]
    fn string_double_copy_contracts_distinct_open_amplitudes() {
        let mut left = ColorOrderedAmplitudes::new(4).unwrap();
        let mut right = ColorOrderedAmplitudes::new(4).unwrap();
        let l = Expr::symbol("A_l");
        let r = Expr::symbol("A_r");
        left.insert(&[0, 1, 2, 3], l.clone()).unwrap();
        right.insert(&[0, 1, 3, 2], r.clone()).unwrap();
        let alpha = Expr::symbol("alpha");
        let h = &alpha * Expr::exact_constant(ExactConstant::Pi);
        let s = Expr::symbol("s");
        let product = KltBasis::standard(4)
            .unwrap()
            .string_klt_amplitude(
                &alpha,
                |i, j| {
                    assert_eq!((i, j), (0, 1));
                    s.clone()
                },
                &left,
                &right,
            )
            .unwrap();
        assert_eq!(product, l * r * symrs::sin(&h * s).div(&h).unwrap());
    }

    #[test]
    fn five_point_klt_uses_all_four_bilinear_terms() {
        let (_, kinematics) = parke_taylor_point(5);
        let mut left = ColorOrderedAmplitudes::new(5).unwrap();
        let mut right = ColorOrderedAmplitudes::new(5).unwrap();
        left.insert(&[0, 1, 2, 3, 4], q(2)).unwrap();
        left.insert(&[0, 2, 1, 3, 4], q(3)).unwrap();
        right.insert(&[0, 1, 2, 4, 3], q(5)).unwrap();
        right.insert(&[0, 2, 1, 4, 3], q(7)).unwrap();
        let basis = KltBasis::standard(5).unwrap();
        assert_eq!(
            basis.klt_amplitude(&kinematics, &left, &right).unwrap(),
            q(3072)
        );

        let mut incomplete = ColorOrderedAmplitudes::new(5).unwrap();
        incomplete.insert(&[0, 1, 2, 4, 3], q(5)).unwrap();
        assert_eq!(
            basis.klt_amplitude(&kinematics, &left, &incomplete),
            Err(KltError::MissingAmplitude(vec![0, 2, 1, 4, 3])),
        );
    }

    #[test]
    fn custom_basis_and_cyclic_orders_do_not_identify_reflections() {
        let (_, kinematics) = parke_taylor_point(4);
        let mut left = ColorOrderedAmplitudes::new(4).unwrap();
        let mut right = ColorOrderedAmplitudes::new(4).unwrap();
        let left_amp = q(3) / q(2);
        left.insert(&[2, 0, 3, 1], left_amp.clone()).unwrap();
        right.insert(&[1, 2, 3, 0], q(5) / q(3)).unwrap();
        assert_eq!(left.get(&[1, 2, 0, 3]).unwrap(), &left_amp);
        assert!(matches!(
            left.get(&[1, 3, 0, 2]),
            Err(KltError::MissingAmplitude(_))
        ));
        assert_eq!(
            KltBasis::new(4, 1, [0, 3])
                .unwrap()
                .klt_amplitude(&kinematics, &left, &right)
                .unwrap(),
            q(-15),
        );
    }

    #[test]
    fn seven_point_klt_is_invariant_under_a_change_of_basis() {
        let (z, kinematics) = parke_taylor_point(7);
        let mut amplitudes = ColorOrderedAmplitudes::new(7).unwrap();
        let mut order = vec![0];
        let mut record = |order: &[usize]| {
            amplitudes.insert(order, parke_taylor(&z, order)).unwrap();
        };
        all_orders(&mut order, &[1, 2, 3, 4, 5, 6], &mut record);
        let first = KltBasis::standard(7)
            .unwrap()
            .klt_amplitude(&kinematics, &amplitudes, &amplitudes)
            .unwrap();
        let second = KltBasis::new(7, 4, [1, 0])
            .unwrap()
            .klt_amplitude(&kinematics, &amplitudes, &amplitudes)
            .unwrap();
        assert!(!first.is_zero());
        assert_eq!(first, second);
    }

    #[test]
    fn fundamental_bcj_detects_a_perturbed_on_shell_amplitude() {
        let (z, kinematics) = parke_taylor_point(6);
        let fixed = [1, 3, 0, 4, 5];
        let mut amplitudes = ColorOrderedAmplitudes::new(6).unwrap();
        for idx in 1..fixed.len() {
            let mut order = fixed.to_vec();
            order.insert(idx, 2);
            amplitudes.insert(&order, parke_taylor(&z, &order)).unwrap();
        }
        assert_eq!(
            fundamental_bcj_residual(&kinematics, &amplitudes, 2, &fixed).unwrap(),
            q(0)
        );

        let perturbed = [1, 2, 3, 0, 4, 5];
        amplitudes
            .insert(&perturbed, parke_taylor(&z, &perturbed) + q(1))
            .unwrap();
        assert_eq!(
            fundamental_bcj_residual(&kinematics, &amplitudes, 2, &fixed).unwrap(),
            q(-6)
        );
    }

    #[test]
    fn kleiss_kuijf_reverses_beta_and_reports_nonzero_residual() {
        let (z, _) = parke_taylor_point(6);
        let mut amplitudes = ColorOrderedAmplitudes::new(6).unwrap();
        let lhs = [0, 1, 3, 5, 2, 4];
        for order in [
            lhs,
            [0, 1, 3, 4, 2, 5],
            [0, 1, 4, 3, 2, 5],
            [0, 1, 4, 2, 3, 5],
            [0, 4, 1, 3, 2, 5],
            [0, 4, 1, 2, 3, 5],
            [0, 4, 2, 1, 3, 5],
        ] {
            amplitudes.insert(&order, parke_taylor(&z, &order)).unwrap();
        }
        assert_eq!(
            kleiss_kuijf_residual(&amplitudes, [0, 5], &[1, 3], &[2, 4]).unwrap(),
            q(0)
        );
        amplitudes
            .insert(&lhs, parke_taylor(&z, &lhs) + q(1))
            .unwrap();
        assert_eq!(
            kleiss_kuijf_residual(&amplitudes, [0, 5], &[1, 3], &[2, 4]).unwrap(),
            q(1)
        );
    }

    #[test]
    fn kleiss_kuijf_uses_the_odd_beta_sign() {
        let (z, _) = parke_taylor_point(5);
        let mut amplitudes = ColorOrderedAmplitudes::new(5).unwrap();
        for order in [[0, 4, 1, 2, 3], [0, 3, 2, 1, 4]] {
            amplitudes.insert(&order, parke_taylor(&z, &order)).unwrap();
        }
        assert_eq!(
            kleiss_kuijf_residual(&amplitudes, [0, 4], &[], &[1, 2, 3]).unwrap(),
            q(0)
        );
    }

    #[test]
    fn three_point_double_copy_uses_the_empty_kernel() {
        let kinematics = Mandelstam::new(vec![vec![q(0); 3]; 3]).unwrap();
        let kernel = MomentumKernel::new(3, 0, &[], &[]).unwrap();
        assert_eq!(kernel.evaluate(&kinematics).unwrap(), q(1));
        assert_eq!(
            kernel
                .string_symbolic(&Expr::symbol("alpha"), |_, _| unreachable!())
                .unwrap(),
            Expr::integer(1)
        );

        let mut amplitudes = ColorOrderedAmplitudes::new(3).unwrap();
        amplitudes.insert(&[0, 1, 2], q(2)).unwrap();
        amplitudes.insert(&[0, 2, 1], q(3)).unwrap();
        assert_eq!(
            KltBasis::standard(3)
                .unwrap()
                .klt_amplitude(&kinematics, &amplitudes, &amplitudes)
                .unwrap(),
            q(6)
        );
    }

    #[test]
    fn rejects_nonconserving_kinematics_and_invalid_orders() {
        assert_eq!(
            Mandelstam::new(vec![
                vec![q(0), q(1), q(0)],
                vec![q(1), q(0), q(0)],
                vec![q(0); 3]
            ]),
            Err(KltError::NonConserving(0)),
        );
        assert_eq!(
            MomentumKernel::new(5, 0, &[1, 2], &[1, 3]),
            Err(KltError::IncompatibleKernelOrders)
        );
        assert_eq!(
            MomentumKernel::new(5, 0, &[0], &[0]),
            Err(KltError::DuplicateLeg(0))
        );
        assert_eq!(KltBasis::new(4, 0, [1, 1]), Err(KltError::DuplicateLeg(1)));
        assert_eq!(
            ColorOrderedAmplitudes::<BigRational>::new(4)
                .unwrap()
                .get(&[0, 1, 2, 4]),
            Err(KltError::LegOutOfRange {
                leg: 4,
                leg_count: 4
            })
        );
    }

    fn q(value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn parke_taylor_point(leg_count: usize) -> (Vec<i64>, Mandelstam) {
        let z: Vec<_> = (0..leg_count as i64).collect();
        let conserving = |mut components: Vec<i64>| {
            let sum: i64 = components.iter().sum();
            let weighted: i64 = z.iter().zip(&components).map(|(z, value)| z * value).sum();
            let last = z[leg_count - 2] * sum - weighted;
            components.extend([-sum - last, last]);
            components
        };
        // Spinors λ_i=(1,z_i) and λ̃_i=(a_i,b_i) with Σ λ_i λ̃_i = 0.
        let a = conserving(z[..leg_count - 2].iter().map(|z| z + 1).collect());
        let b = conserving(z[..leg_count - 2].iter().map(|z| (z + 1).pow(2)).collect());
        let entries = (0..leg_count)
            .map(|i| {
                (0..leg_count)
                    .map(|j| q((z[j] - z[i]) * (a[j] * b[i] - a[i] * b[j])))
                    .collect()
            })
            .collect();
        (z, Mandelstam::new(entries).unwrap())
    }

    fn parke_taylor(z: &[i64], order: &[usize]) -> BigRational {
        let denominator: i64 = order
            .iter()
            .zip(order.iter().cycle().skip(1))
            .map(|(&i, &j)| z[j] - z[i])
            .product();
        q(1) / q(denominator)
    }

    fn all_orders(order: &mut Vec<usize>, remaining: &[usize], visit: &mut impl FnMut(&[usize])) {
        if remaining.is_empty() {
            visit(order);
            return;
        }
        for (idx, &leg) in remaining.iter().enumerate() {
            let mut rest = remaining.to_vec();
            rest.remove(idx);
            order.push(leg);
            all_orders(order, &rest, visit);
            order.pop();
        }
    }
}
