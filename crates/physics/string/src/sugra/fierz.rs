//! Completeness of an irreducible complex Clifford module in an oriented orthonormal frame.
//!
//! The free-index rearrangement need not be diagonal in the crossed blade ranks.
//! Only the Lorentz-scalar contraction has a universal coefficient per rank.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_tensor::Index;
use thiserror::Error;

use super::gamma::{GammaAlgebra, GammaError, GammaSignature, GammaTrace};
pub use super::matrices::*;

/// Eigenvalue of the normalized volume operator on a Weyl spinor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chirality {
    Positive,
    Negative,
}

/// Swapping the second and fourth spinors introduces a minus sign for odd fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Statistics {
    Commuting,
    Grassmann,
}

/// In an orthonormal blade basis the only possible complex phase is a power of i.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FierzCoefficient {
    Real(BigRational),
    Imaginary(BigRational),
}

/// Coefficient times Γ(left)ᵢₗ Γ(right)ₖⱼ, with both blades in increasing upper-index order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FierzTerm {
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub coefficient: FierzCoefficient,
}

/// A trace-orthogonal basis for a Dirac module or a pair of Weyl bilinear blocks.
#[derive(Debug, Clone, Copy)]
pub struct FierzBasis {
    signature: GammaSignature,
    rows: Option<(Chirality, Chirality)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FierzError {
    #[error(transparent)]
    Gamma(#[from] GammaError),
    #[error("Weyl projection requires an even dimension, got {0}")]
    OddWeyl(usize),
    #[error("axis {axis} lies outside the {dimension}-dimensional frame")]
    Axis { axis: usize, dimension: usize },
    #[error("a blade of rank {rank} exceeds dimension {dimension}")]
    Rank { rank: usize, dimension: usize },
}

impl FierzBasis {
    /// In odd dimension the normalized central volume acts as +1.
    pub fn dirac(signature: GammaSignature) -> Self {
        Self {
            signature,
            rows: None,
        }
    }

    /// The two eigenvalues refer to the outgoing (barred) rows i,k of Aᵢⱼ Bₖₗ.
    /// The two incoming eigenvalues are then fixed by the parities of A and B.
    pub fn weyl(
        signature: GammaSignature,
        row_a: Chirality,
        row_b: Chirality,
    ) -> Result<Self, FierzError> {
        if !signature.dimension().is_multiple_of(2) {
            return Err(FierzError::OddWeyl(signature.dimension()));
        }
        Ok(Self {
            signature,
            rows: Some((row_a, row_b)),
        })
    }

    /// Rearrange the components (Γ(a))ᵢⱼ (Γ(b))ₖₗ in the crossed order i,l;k,j.
    /// Axes label antisymmetrized upper indices; repeated axes give zero. This streams
    /// the nonzero terms, one per independent crossed left blade, without materializing
    /// any matrices. Odd Dirac and chiral bases keep the lower rank of a dual pair;
    /// at middle rank the representative omits the last axis.
    pub fn rearrange(
        &self,
        a: &[usize],
        b: &[usize],
        statistics: Statistics,
    ) -> Result<impl Iterator<Item = FierzTerm> + '_, FierzError> {
        let dimension = self.signature.dimension();
        let (a, sign_a) = ordered_indices(a, dimension)?;
        let (b, sign_b) = ordered_indices(b, dimension)?;
        let prefactor = sign_a * sign_b * statistics.sign();
        let folded = self.folds_volume();
        let end = if folded { dimension / 2 } else { dimension };
        let parity = self.crossed_parity(b.len());
        let a_xor_b = blade_product(&a, &b, self.signature.negative()).0;
        let norm = self.block_dimension();
        Ok((0..=end)
            .filter(move |r| prefactor != 0 && parity.is_none_or(|p| r % 2 == p))
            .flat_map(move |rank| {
                let tie = folded && rank == dimension - rank;
                combinations(dimension - usize::from(tie), rank)
            })
            .map(move |left| {
                let mut right = blade_product(&a_xor_b, &left, self.signature.negative()).0;
                if folded
                    && (right.len() > dimension - right.len()
                        || (right.len() == dimension - right.len()
                            && right.last() == Some(&(dimension - 1))))
                {
                    right = (0..dimension)
                        .filter(|i| right.binary_search(i).is_err())
                        .collect();
                }
                let (sign, volume) =
                    crossed_trace(self.signature.negative(), &a, &b, &left, &right);
                let eig = if volume && matches!(self.rows, Some((Chirality::Negative, _))) {
                    -1
                } else {
                    1
                };
                let imag = volume && self.signature.volume_phase_exponent() == 1;
                let signed = prefactor * sign * eig * if imag { -1 } else { 1 };
                let magnitude = BigRational::new(BigInt::from(signed), norm.clone());
                let coefficient = if imag {
                    FierzCoefficient::Imaginary(magnitude)
                } else {
                    FierzCoefficient::Real(magnitude)
                };
                FierzTerm {
                    left,
                    right,
                    coefficient,
                }
            }))
    }

    /// Abstract-index coefficient of the crossed channel `Γᴵᵢₗ Γᴶₖⱼ`. Unlike
    /// `rearrange`, these are Einstein sums over all ordered tuples. Pass `[A,B]`
    /// for the input blades and `[I,J]` for the *dual* slots (lower indices for
    /// upper crossed blades). The result carries those slots and all uncontracted
    /// input indices, and can be converted to real and imaginary tensor sums.
    ///
    /// Returns `None` for a rank excluded by duality or chirality. For an allowed
    /// channel it computes `tr(A Γ_J B Γ_I)` with the projector on the first row,
    /// the reversed-blade signs, `1/(N² r! s!)`, and half weight for each Weyl
    /// middle grade. Summing all returned channels reproduces the open-index tensor.
    pub fn abstract_channel(
        &self,
        [a, b]: [&[Index]; 2],
        [i, j]: [&[Index]; 2],
        statistics: Statistics,
    ) -> Result<Option<GammaTrace>, FierzError> {
        let d = self.signature.dimension();
        let end = if self.folds_volume() { d / 2 } else { d };
        let allowed =
            |r: usize, q: usize| r <= end && self.crossed_parity(q).is_none_or(|p| r % 2 == p);
        if !allowed(i.len(), b.len()) || !allowed(j.len(), a.len()) {
            return Ok(None);
        }
        let algebra = GammaAlgebra::new(self.signature);
        let word = [a, j, b, i];
        let trace = match self.rows {
            None => algebra.trace(&word)?,
            Some((row, _)) => algebra.weyl_trace(&word, row == Chirality::Positive)?,
        };
        let dimension = self.block_dimension();
        let mut denominator = &dimension * &dimension;
        for r in [i.len(), j.len()] {
            for k in 2..=r {
                denominator *= k;
            }
            if self.rows.is_some() && r == d - r {
                denominator *= 2;
            }
        }
        let sign = reversal(i.len()) * reversal(j.len()) * statistics.sign();
        Ok(Some(
            trace.scaled(BigRational::new(sign.into(), denominator))?,
        ))
    }

    /// Rank weights in Σ_{|P|=p} Γᴾᵢⱼ Γ_Pₖₗ = Σᵣ cᵣ Σ_{|I|=r} Γᴵᵢₗ Γ_Iₖⱼ.
    /// Increasing tuples are summed exactly once (a full Einstein p-tuple sum
    /// instead contributes p!). The crossed sum uses independent representatives
    /// as in `rearrange`; in particular it contains only half the middle-grade
    /// blades on a Weyl block. Allowed ranks with zero coefficient are retained.
    pub fn contracted(
        &self,
        rank: usize,
        statistics: Statistics,
    ) -> Result<Vec<(usize, BigRational)>, FierzError> {
        let dimension = self.signature.dimension();
        if rank > dimension {
            return Err(FierzError::Rank { rank, dimension });
        }
        let norm = self.block_dimension();
        let parity = self.crossed_parity(rank);
        let algebra = GammaAlgebra::new(self.signature);
        let end = if self.folds_volume() {
            dimension / 2
        } else {
            dimension
        };
        Ok((0..=end)
            .filter(|r| parity.is_none_or(|p| r % 2 == p))
            .map(|r| {
                let numerator = algebra.sandwich_blade_sum(rank, r);
                let sign = reversal(r) * statistics.sign();
                (r, BigRational::new(numerator * sign, norm.clone()))
            })
            .collect())
    }

    fn folds_volume(&self) -> bool {
        self.rows.is_some() || !self.signature.dimension().is_multiple_of(2)
    }

    fn block_dimension(&self) -> BigInt {
        self.signature.spinors().dimension() >> usize::from(self.rows.is_some())
    }

    fn crossed_parity(&self, right_rank: usize) -> Option<usize> {
        self.rows
            .map(|(a, b)| (right_rank % 2) ^ usize::from(a != b))
    }
}

impl Statistics {
    fn sign(self) -> i8 {
        match self {
            Self::Commuting => 1,
            Self::Grassmann => -1,
        }
    }
}

fn ordered_indices(axes: &[usize], dimension: usize) -> Result<(Vec<usize>, i8), FierzError> {
    if let Some(&axis) = axes.iter().find(|&&i| i >= dimension) {
        return Err(FierzError::Axis { axis, dimension });
    }
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    let sign = if sorted.windows(2).any(|p| p[0] == p[1]) {
        0
    } else {
        let odd = axes.iter().enumerate().fold(false, |odd, (i, a)| {
            (axes[..i].iter().filter(|b| *b > a).count() % 2 == 1) ^ odd
        });
        if odd { -1 } else { 1 }
    };
    Ok((sorted, sign))
}

fn crossed_trace(
    negative: usize,
    a: &[usize],
    b: &[usize],
    i: &[usize],
    j: &[usize],
) -> (i8, bool) {
    // Tr[A J⁻¹ B I⁻¹] has support only on the scalar and projected volume.
    let (aj, s1) = blade_product(a, j, negative);
    let (ajb, s2) = blade_product(&aj, b, negative);
    let (trace, s3) = blade_product(&ajb, i, negative);
    let sign = s1 * s2 * s3 * blade_square(i, negative) * blade_square(j, negative);
    (sign, !trace.is_empty())
}

fn blade_product(a: &[usize], b: &[usize], negative: usize) -> (Vec<usize>, i8) {
    let mut out = Vec::new();
    let mut sign = 1;
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Equal => {
                if (a.len() - i - 1) % 2 != usize::from(a[i] < negative) {
                    sign = -sign;
                }
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => {
                if (a.len() - i) % 2 == 1 {
                    sign = -sign;
                }
                out.push(b[j]);
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    (out, sign)
}

fn blade_square(axes: &[usize], negative: usize) -> i8 {
    let spatial_sign = if axes.partition_point(|&i| i < negative) % 2 == 1 {
        -1
    } else {
        1
    };
    spatial_sign * reversal(axes.len())
}

fn reversal(rank: usize) -> i8 {
    if rank & 2 == 0 { 1 } else { -1 }
}

fn combinations(n: usize, k: usize) -> impl Iterator<Item = Vec<usize>> {
    std::iter::successors(Some((0..k).collect::<Vec<_>>()), move |previous| {
        let p = (0..k).rfind(|&j| previous[j] < n - k + j)?;
        let mut next = previous[..p].to_vec();
        let first = previous[p] + 1;
        next.extend(first..first + (k - p));
        Some(next)
    })
}
