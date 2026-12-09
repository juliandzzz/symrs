//! Standard unitary braidings in the gauges of the fusion-category catalog.

use num_bigint::BigInt;
use symrs::Expr;

use super::{BraidedCategory, RSymbolKey, phase};
use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};
use crate::topological_order::fusion::{FSymbolKey, FSymbols, FusionCategory, FusionRing, catalog};

/// The semion theory, with `R(1,1;0) = i` on the nontrivial cyclic label `1`.
pub fn semion_category() -> Result<BraidedCategory> {
    zn_modular_category(2, 1)
}

/// The opposite semion theory, with `R(1,1;0) = -i`.
pub fn antisemion_category() -> Result<BraidedCategory> {
    zn_modular_category(2, 3)
}

/// The toric-code modular category, labeled `1, e, m, ψ`.
///
/// The associator is trivial, and a crossing has sign
/// `(-1)^(electric charge of the first label × magnetic charge of the second)`.
pub fn toric_code_mtc() -> Result<BraidedCategory> {
    let labels = ["1", "e", "m", "ψ"].map(str::to_owned).into();
    let ring = ring_from_entries(labels, (0..4).collect(), |a, b, c| usize::from(a ^ b == c))?;
    let fusion = fusion_from_entries(ring, |_| Expr::integer(1))?;
    BraidedCategory::from_entries(fusion, |RSymbolKey { a, b, .. }| {
        phase((a & 1) * (b >> 1), 2)
    })
}

/// The double-semion modular category, labeled `1, s, s̄, b`.
pub fn double_semion_mtc() -> Result<BraidedCategory> {
    antisemion_category()?.deligne_with_labels(&semion_category()?, |i, j| {
        ["1", "s", "s̄", "b"][2 * i + j].to_owned()
    })
}

/// The Fibonacci modular category with twist `exp(4πi/5)` on `τ`.
pub fn fibonacci_mtc() -> Result<BraidedCategory> {
    BraidedCategory::from_entries(
        catalog::fibonacci_category()?,
        |RSymbolKey { c, .. }| {
            if c == 0 { phase(-2, 5) } else { phase(3, 10) }
        },
    )
}

/// The Ising modular category with twist `exp(πi/8)` on `σ`.
pub fn ising_mtc() -> Result<BraidedCategory> {
    BraidedCategory::from_entries(catalog::ising_category()?, |RSymbolKey { a, b, c }| match (
        a, b, c,
    ) {
        (1, 1, 0) => phase(-1, 16),
        (1, 1, 2) => phase(3, 16),
        (2, 2, 0) => Expr::integer(-1),
        (1, 2, 1) | (2, 1, 1) => phase(-1, 4),
        _ => unreachable!("non-unit Ising fusion channel"),
    })
}

/// The positive-chirality `SU(2)_k` modular category in doubled-spin labels.
///
/// In channel `a ⊗ b → c` the exchange phase is
/// `(-1)^((a+b-c)/2) exp(πi [c(c+2)-a(a+2)-b(b+2)] / [4(k+2)])`.
///
/// # Errors
///
/// Returns an error when `k` is zero or the rank `k + 1` exceeds the default limit.
pub fn su2_k_mtc(k: usize) -> Result<BraidedCategory> {
    let fusion = catalog::su2_k_category(k)?;
    let denominator = 8 * (k + 2);
    let casimir = |a| BigInt::from(a) * (a + 2);
    BraidedCategory::from_entries(fusion, |RSymbolKey { a, b, c }| {
        let mut exponent = casimir(c) - casimir(a) - casimir(b);
        if !((a + b - c) / 2).is_multiple_of(2) {
            exponent += denominator / 2;
        }
        phase(exponent, denominator)
    })
}

/// The pointed modular category on cyclic labels `0..n-1`.
///
/// Write `m = n` for odd `n` and `m = 2n` for even `n`. The twist of `a`
/// is `exp(2πi p a²/m)`, and `R(a,b;a+b mod n) = exp(2πi p ab/m)`.
/// The odd-order associator is trivial; the even-order associator is
/// `(-1)^(a⌊(b+c)/n⌋)` in the carry gauge.
///
/// # Errors
///
/// Returns an error if `n` is zero, `p` is not coprime to `n`, or `n`
/// exceeds the default rank limit.
pub fn zn_modular_category(n: usize, p: usize) -> Result<BraidedCategory> {
    if n == 0 {
        return Err(TopologicalOrderError::EmptyObjects);
    }
    if gcd(p, n) != 1 {
        return Err(TopologicalOrderError::InvalidParameter {
            detail: format!("p={p} must be coprime to n={n} for nondegenerate cyclic braiding"),
        });
    }
    let even = n.is_multiple_of(2);
    let fusion = catalog::zn_twisted_category(n, if even { n / 2 } else { 0 })?;
    let denominator = if even { 2 * n } else { n };
    let p = p % denominator;
    BraidedCategory::from_entries(fusion, |RSymbolKey { a, b, .. }| {
        phase(p * a * b, denominator)
    })
}

/// Super vector spaces, with trivial associator and `R(1,1;0) = -1`.
/// This symmetric category is not modular.
pub fn svec_category() -> Result<BraidedCategory> {
    BraidedCategory::from_entries(catalog::zn_category(2)?, |_| Expr::integer(-1))
}

/// The Deligne product with componentwise fusion, associator and braiding.
///
/// The right index varies fastest; labels are pairs of quoted factor labels.
///
/// # Errors
///
/// Returns a resource-limit error if the product rank exceeds the default limit.
pub fn deligne_product(left: &BraidedCategory, right: &BraidedCategory) -> Result<BraidedCategory> {
    left.deligne_with_labels(right, |i, j| {
        format!("({:?}, {:?})", left.ring().label(i), right.ring().label(j))
    })
}

impl BraidedCategory {
    fn deligne_with_labels(
        &self,
        right: &BraidedCategory,
        label: impl Fn(usize, usize) -> String,
    ) -> Result<BraidedCategory> {
        let left_ring = self.ring();
        let right_ring = right.ring();
        let stride = right_ring.rank();
        let limit = TopologicalOrderLimits::default().max_rank;
        let rank = left_ring
            .rank()
            .checked_mul(stride)
            .filter(|&rank| rank <= limit)
            .ok_or(TopologicalOrderError::LimitExceeded {
                resource: "max_rank",
                limit,
            })?;
        let split = |i| (i / stride, i % stride);
        let labels = (0..rank)
            .map(|i| {
                let (l, r) = split(i);
                label(l, r)
            })
            .collect();
        let duals = (0..rank)
            .map(|i| {
                let (l, r) = split(i);
                left_ring.dual(l) * stride + right_ring.dual(r)
            })
            .collect();
        let ring = ring_from_entries(labels, duals, |a, b, c| {
            let [(a_l, a_r), (b_l, b_r), (c_l, c_r)] = [a, b, c].map(split);
            left_ring.n(a_l, b_l, c_l) * right_ring.n(a_r, b_r, c_r)
        })?;
        let left_fusion = self.fusion_category();
        let right_fusion = right.fusion_category();
        let fusion = fusion_from_entries(ring, |FSymbolKey { a, b, c, d, e, f }| {
            let [
                (a_l, a_r),
                (b_l, b_r),
                (c_l, c_r),
                (d_l, d_r),
                (e_l, e_r),
                (f_l, f_r),
            ] = [a, b, c, d, e, f].map(split);
            Expr::mul([
                left_fusion.f_symbol(a_l, b_l, c_l, d_l, e_l, f_l),
                right_fusion.f_symbol(a_r, b_r, c_r, d_r, e_r, f_r),
            ])
        })?;
        Self::from_entries(fusion, |RSymbolKey { a, b, c }| {
            let [(a_l, a_r), (b_l, b_r), (c_l, c_r)] = [a, b, c].map(split);
            Expr::mul([self.r_symbol(a_l, b_l, c_l), right.r_symbol(a_r, b_r, c_r)])
        })
    }

    fn from_entries(fusion: FusionCategory, entry: impl Fn(RSymbolKey) -> Expr) -> Result<Self> {
        let vacuum = fusion.ring().vacuum();
        let symbols = fusion
            .ring()
            .admissible_triples()
            .into_iter()
            .filter(|&(a, b, _)| a != vacuum && b != vacuum)
            .map(|(a, b, c)| {
                let key = RSymbolKey { a, b, c };
                (key, entry(key))
            })
            .collect();
        Self::new(fusion, symbols)
    }
}

fn fusion_from_entries(
    ring: FusionRing,
    entry: impl Fn(FSymbolKey) -> Expr,
) -> Result<FusionCategory> {
    let mut symbols = FSymbols::new();
    for (a, b, e) in ring.admissible_triples() {
        if a == ring.vacuum() || b == ring.vacuum() {
            continue;
        }
        for c in 1..ring.rank() {
            let right = ring.fuse(b, c);
            for (d, _) in ring.fuse(e, c) {
                for &(f, _) in &right {
                    if ring.n(a, f, d) != 0 {
                        let key = FSymbolKey { a, b, c, d, e, f };
                        symbols.insert(key, entry(key));
                    }
                }
            }
        }
    }
    FusionCategory::new(ring, symbols)
}

fn ring_from_entries(
    labels: Vec<String>,
    duals: Vec<usize>,
    entry: impl Fn(usize, usize, usize) -> usize,
) -> Result<FusionRing> {
    let rank = labels.len();
    let rules = (0..rank)
        .map(|a| {
            (0..rank)
                .map(|b| (0..rank).map(|c| entry(a, b, c)).collect())
                .collect()
        })
        .collect();
    FusionRing::new(labels, duals, rules)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
