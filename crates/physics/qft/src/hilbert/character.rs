//! Sparse torus arithmetic and shared irreducible characters and Weyl factors.

use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::{Add, AddAssign, Mul};
use std::sync::LazyLock;

use num_bigint::BigInt;
use num_traits::{One, ToPrimitive, Zero};

use super::Su3Rep;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SparseLaurent<const N: usize, E: Ord, C>(BTreeMap<[E; N], C>);

pub(super) type Laurent<const N: usize> = SparseLaurent<N, i64, BigInt>;

impl<const N: usize, E: Ord, C> Default for SparseLaurent<N, E, C> {
    fn default() -> Self {
        Self(BTreeMap::new())
    }
}

impl<const N: usize, E: Ord, C> SparseLaurent<N, E, C> {
    pub(super) fn one() -> Self
    where
        E: Zero,
        C: One,
    {
        Self(BTreeMap::from([(
            std::array::from_fn(|_| E::zero()),
            C::one(),
        )]))
    }

    pub(super) fn terms(&self) -> impl Iterator<Item = (&[E; N], &C)> {
        self.0.iter()
    }

    pub(super) fn coefficient(&self, weight: &[E; N]) -> Option<&C> {
        self.0.get(weight)
    }

    pub(super) fn add_term(&mut self, weight: [E; N], coefficient: C)
    where
        C: Zero + AddAssign,
    {
        if coefficient.is_zero() {
            return;
        }
        match self.0.entry(weight) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }

    pub(super) fn multiply(&self, rhs: &Self) -> Self
    where
        C: Zero + AddAssign,
        for<'a, 'b> &'a E: Add<&'b E, Output = E>,
        for<'a, 'b> &'a C: Mul<&'b C, Output = C>,
    {
        let mut result = Self::default();
        for (a, ac) in self.terms() {
            for (b, bc) in rhs.terms() {
                result.add_term(std::array::from_fn(|i| &a[i] + &b[i]), ac * bc);
            }
        }
        result
    }

    pub(super) fn map_exponents(&self, map: impl Fn(&E) -> E) -> Self
    where
        C: Clone + Zero + AddAssign,
    {
        let mut result = Self::default();
        for (weight, coefficient) in self.terms() {
            result.add_term(
                std::array::from_fn(|i| map(&weight[i])),
                coefficient.clone(),
            );
        }
        result
    }
}

impl<const N: usize> Laurent<N> {
    pub(super) fn scaled_weights(&self, power: u16) -> Self {
        self.map_exponents(|w| w * i64::from(power))
    }
}

pub(super) fn su2_character(highest_weight: u32) -> Laurent<1> {
    let n = i64::from(highest_weight);
    SparseLaurent((-n..=n).step_by(2).map(|w| ([w], BigInt::one())).collect())
}

pub(super) fn su3_character(rep: Su3Rep) -> Laurent<2> {
    let [p, q] = rep.dynkin_labels().map(i64::from);
    let mut result = Laurent::default();
    // Gelfand–Tsetlin patterns interlace the GL(3) row (p+q,q,0).
    // Eliminate the third eigenvalue using z3=(z1 z2)^(-1).
    for a in q..=p + q {
        for b in 0..=q {
            let third = p + 2 * q - a - b;
            for c in b..=a {
                result.add_term([c - third, a + b - c - third], BigInt::one());
            }
        }
    }
    result
}

pub(super) fn su2_singlet(character: &Laurent<1>) -> BigInt {
    SU2_DENSITIES.singlet(character)
}

pub(super) fn su3_singlet(character: &Laurent<2>) -> BigInt {
    SU3_DENSITIES.singlet(character)
}

pub(super) fn su2_haar_weight(exponent: &BigInt) -> Option<&'static BigInt> {
    SU2_DENSITIES.monomial_weight([exponent])
}

pub(super) fn su3_haar_weight(exponents: [&BigInt; 2]) -> Option<&'static BigInt> {
    SU3_DENSITIES.monomial_weight(exponents)
}

static SU2_DENSITIES: LazyLock<WeylDensities<1>> = LazyLock::new(|| WeylDensities::new(&[[2]]));
static SU3_DENSITIES: LazyLock<WeylDensities<2>> =
    LazyLock::new(|| WeylDensities::new(&[[1, -1], [1, 2], [2, 1]]));

struct WeylDensities<const N: usize> {
    positive: Laurent<N>,
    full: Laurent<N>,
}

impl<const N: usize> WeylDensities<N> {
    fn new(positive_roots: &[[i64; N]]) -> Self {
        let mut positive = Laurent::one();
        for &root in positive_roots {
            let mut factor = Laurent::one();
            factor.add_term(root, -BigInt::one());
            positive = positive.multiply(&factor);
        }
        let full = positive.multiply(&positive.map_exponents(|w| -w));
        Self { positive, full }
    }

    fn singlet(&self, character: &Laurent<N>) -> BigInt {
        // One denominator is equivalent to normalized Haar only on Weyl-invariant input.
        self.positive
            .terms()
            .filter_map(|(weight, coefficient)| {
                character
                    .coefficient(&weight.map(|w| -w))
                    .map(|c| c * coefficient)
            })
            .sum()
    }

    fn monomial_weight(&self, exponents: [&BigInt; N]) -> Option<&BigInt> {
        // The density has fixed finite support; a larger exponent cannot meet it.
        let mut weight = [0; N];
        for (w, exponent) in weight.iter_mut().zip(exponents) {
            *w = exponent.to_i64()?.checked_neg()?;
        }
        self.full.coefficient(&weight)
    }
}
