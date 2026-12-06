use std::num::NonZeroU32;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Expr, ExprError};

use super::{BetheError, BetheRatio, neg, offset};

/// An isolated two-magnon mode at fixed total momentum on the infinite chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoMagnonBoundState {
    energy: BigRational,
    decay_ratio_squared: BigRational,
}

impl TwoMagnonBoundState {
    /// Energy relative to the all-up vacuum.
    pub fn energy(&self) -> &BigRational {
        &self.energy
    }

    /// Squared magnitude of the amplitude ratio at successive relative separations.
    pub fn decay_ratio_squared(&self) -> &BigRational {
        &self.decay_ratio_squared
    }
}

/// Find the two-magnon bound mode at fixed total momentum `K`, given `cos(K)`.
///
/// With `c = cos(K/2)`, relative hopping is `2c`. The bulk and adjacent-pair
/// diagonals are `−4Δ` and `−2Δ`, respectively. Matching a relative wave
/// proportional to `ρ^(r−1)` gives `ρ = c/Δ` and `E = −2Δ + 2c²/Δ`.
/// The wave is square-summable in relative separation exactly when `|ρ| < 1`;
/// equality is an unbound threshold. At `Δ = 0` no isolated bound mode exists.
/// This is an infinite-chain criterion, not a finite-ring rapidity assignment.
///
/// # Errors
/// Returns [`BetheError::InvalidMomentumCosine`] if `cos(K)` is outside `[-1, 1]`.
pub fn two_magnon_bound_state(
    cos_k: &BigRational,
    delta: &BigRational,
) -> Result<Option<TwoMagnonBoundState>, BetheError> {
    let one = BigRational::one();
    if cos_k.abs() > one {
        return Err(BetheError::InvalidMomentumCosine);
    }
    if delta.is_zero() {
        return Ok(None);
    }
    let twice_delta = delta + delta;
    let twice_cos_half_sq = cos_k + &one;
    let decay_ratio_squared = &twice_cos_half_sq / (&twice_delta * delta);
    if decay_ratio_squared >= one {
        return Ok(None);
    }
    let energy = twice_cos_half_sq / delta - twice_delta;
    Ok(Some(TwoMagnonBoundState {
        energy,
        decay_ratio_squared,
    }))
}

/// Ideal string data: constituent rapidities and telescoped total momentum and energy.
///
/// These are exact identities for the string ansatz, not an assertion that the
/// uncorrected string is a regular finite-volume Bethe solution. Adjacent
/// constituents can sit on scattering zeros/poles; cancellations are taken before
/// evaluating collective quantities. The collective ratios can still have poles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BetheString {
    rapidities: Vec<Expr>,
    momentum: BetheRatio,
    energy: BetheRatio,
}

impl BetheString {
    /// Constituents in the rapidity coordinates of the chosen constructor.
    pub fn rapidities(&self) -> &[Expr] {
        &self.rapidities
    }

    /// Telescoped product of the constituent momentum phases.
    pub fn momentum(&self) -> &BetheRatio {
        &self.momentum
    }

    /// Telescoped sum of the constituent energies in the zero-vacuum convention.
    pub fn energy(&self) -> &BetheRatio {
        &self.energy
    }
}

/// XXX string of length `n`, with constituent rapidities `xⱼ = center+n−1−2j`.
/// In these coordinates the total phase is `(center+n)/(center−n)` and the
/// total energy is `4n/(center²−n²)`.
pub fn xxx_string(center: &Expr, length: NonZeroU32) -> BetheString {
    let n = i64::from(length.get());
    let rapidities = (0..n).map(|j| offset(center, n - 1 - 2 * j)).collect();
    let left = offset(center, n);
    let right = offset(center, -n);
    BetheString {
        rapidities,
        energy: BetheRatio {
            numerator: Expr::integer(4 * n),
            denominator: Expr::mul([left.clone(), right.clone()]),
        },
        momentum: BetheRatio {
            numerator: left,
            denominator: right,
        },
    }
}

/// XXZ string `tⱼ = center q^(n−1−2j)` in multiplicative rapidities.
/// For `r = q^n`, the total phase is `(r center−1)/(center−r)` and the total
/// energy is `(q−q⁻¹) center (r²−1)/((center−r)(r center−1))`.
///
/// # Errors
/// Returns an expression error for `q = 0` or an undefined constituent power.
pub fn xxz_string(center: &Expr, q: &Expr, length: NonZeroU32) -> Result<BetheString, ExprError> {
    let n = i64::from(length.get());
    let (q, q_inv) = super::xxz_parameter(q)?;
    let rapidities = (0..n)
        .map(|j| {
            Ok(Expr::mul([
                center.clone(),
                Expr::pow(q.clone(), n - 1 - 2 * j)?,
            ]))
        })
        .collect::<Result<_, ExprError>>()?;
    let r = Expr::pow(q.clone(), n)?;
    let momentum = super::xxz_momentum_ratio(center, &r);
    let energy = BetheRatio {
        numerator: Expr::mul([
            Expr::add([q.clone(), neg(q_inv)]),
            center.clone(),
            offset(&Expr::pow(r, 2)?, -1),
        ]),
        denominator: Expr::mul([momentum.numerator.clone(), momentum.denominator.clone()]),
    };
    Ok(BetheString {
        rapidities,
        momentum,
        energy,
    })
}

/// Fused XXX scattering of two ideal strings, in terms of their center difference.
/// The constituent product telescopes to `F_|n−m| F_(n+m)` with the intermediate
/// factors at step two squared, where `F_d(u) = (u−d)/(u+d)` and `F_0 = 1`.
pub fn xxx_string_scattering(difference: &Expr, n: NonZeroU32, m: NonZeroU32) -> BetheRatio {
    fuse(fusion_orders(n, m).map(|d| BetheRatio {
        numerator: offset(difference, -d),
        denominator: offset(difference, d),
    }))
}

/// Fused XXZ scattering of two ideal strings at nonzero `q`.
/// The factor of order `d` is `(left − q^d right)/(q^d left − right)`;
/// the same multiplicities apply as for [`xxx_string_scattering`].
///
/// # Errors
/// Returns an expression error at `q = 0` or for an undefined power.
pub fn xxz_string_scattering(
    left: &Expr,
    right: &Expr,
    q: &Expr,
    n: NonZeroU32,
    m: NonZeroU32,
) -> Result<BetheRatio, ExprError> {
    let (q, _) = super::xxz_parameter(q)?;
    let factors = fusion_orders(n, m)
        .map(|d| {
            let power = Expr::pow(q.clone(), d)?;
            Ok(BetheRatio {
                numerator: Expr::add([
                    left.clone(),
                    neg(Expr::mul([power.clone(), right.clone()])),
                ]),
                denominator: Expr::add([Expr::mul([power, left.clone()]), neg(right.clone())]),
            })
        })
        .collect::<Result<Vec<_>, ExprError>>()?;
    Ok(fuse(factors))
}

fn fusion_orders(n: NonZeroU32, m: NonZeroU32) -> impl Iterator<Item = i64> {
    let (n, m) = (i64::from(n.get()), i64::from(m.get()));
    let low = (n - m).abs();
    [low, n + m]
        .into_iter()
        .filter(|&d| d != 0)
        .chain((1..n.min(m)).flat_map(move |i| [low + 2 * i; 2]))
}

fn fuse(factors: impl IntoIterator<Item = BetheRatio>) -> BetheRatio {
    let (numerators, denominators): (Vec<_>, Vec<_>) = factors
        .into_iter()
        .map(|f| (f.numerator, f.denominator))
        .unzip();
    BetheRatio {
        numerator: Expr::mul(numerators),
        denominator: Expr::mul(denominators),
    }
}
