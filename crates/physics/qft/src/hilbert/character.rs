//! Sparse torus arithmetic and shared irreducible characters and Weyl factors.

use std::convert::Infallible;
use std::sync::LazyLock;

use num_bigint::BigInt;
use num_traits::{One, ToPrimitive};
use symrs::lie::{Irrep, LieError, LieLimits, SimpleLieAlgebra, SimpleLieType};
use symrs_algebra::polynomial::SparseLaurent;

use super::Su3Rep;

pub(super) type Laurent<const N: usize> = SparseLaurent<[i64; N], BigInt>;

pub(super) fn su2_character(highest_weight: u32) -> Laurent<1> {
    let n = i64::from(highest_weight);
    (-n..=n).step_by(2).map(|w| ([w], BigInt::one())).collect()
}

pub(super) fn su3_character(rep: Su3Rep) -> Laurent<2> {
    let Ok(character) = try_su3_character(rep, || Ok::<_, Infallible>(()));
    character
}

pub(super) fn try_su3_character<Err>(
    rep: Su3Rep,
    poll: impl Fn() -> Result<(), Err>,
) -> Result<Laurent<2>, Err> {
    let [p, q] = rep.dynkin_labels().map(i64::from);
    let mut result = Laurent::default();
    // Gelfand–Tsetlin patterns interlace the GL(3) row (p+q,q,0).
    // Eliminate the third eigenvalue using z3=(z1 z2)^(-1).
    for a in q..=p + q {
        for b in 0..=q {
            poll()?;
            let third = p + 2 * q - a - b;
            for c in b..=a {
                result.add_term([c - third, a + b - c - third], BigInt::one());
            }
        }
    }
    Ok(result)
}

pub(super) fn so5_character([first, second]: [u16; 2]) -> Result<Laurent<2>, LieError> {
    let [a, b] = [first, second].map(i64::from);
    let algebra = SimpleLieAlgebra::new(SimpleLieType::B(2))?;
    // Orthogonal weights (a,b) have B₂ Dynkin labels (a-b,2b). The even
    // spinor label stays even throughout a tensor representation.
    let irrep = Irrep::new(&algebra, vec![a - b, 2 * b])?;
    let mut character = Laurent::default();
    for (weight, multiplicity) in irrep.weight_system(LieLimits::default())? {
        let y = weight[1] / 2;
        character.add_term([weight[0] + y, y], multiplicity);
    }
    Ok(character)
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

pub(super) fn so5_haar_weight(exponents: [&BigInt; 2]) -> Option<&'static BigInt> {
    SO5_DENSITIES.monomial_weight(exponents)
}

pub(super) fn so5_multiplicity(
    [a, b]: [i64; 2],
    mut coefficient: impl FnMut([i64; 2]) -> BigInt,
) -> BigInt {
    // The highest-weight coefficient of χ ∏_{α>0} (1 - e^{-α}) is its multiplicity.
    SO5_DENSITIES
        .positive
        .terms()
        .map(|(&[x, y], sign)| sign * coefficient([a + x, b + y]))
        .sum()
}

static SU2_DENSITIES: LazyLock<WeylDensities<1>> = LazyLock::new(|| WeylDensities::new(&[[2]]));
static SU3_DENSITIES: LazyLock<WeylDensities<2>> =
    LazyLock::new(|| WeylDensities::new(&[[1, -1], [1, 2], [2, 1]]));
static SO5_DENSITIES: LazyLock<WeylDensities<2>> =
    LazyLock::new(|| WeylDensities::new(&[[1, -1], [1, 1], [1, 0], [0, 1]]));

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
                    .as_map()
                    .get(&weight.map(|w| -w))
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
        self.full.as_map().get(&weight)
    }
}
