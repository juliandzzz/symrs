//! A rigorous, nonoptimal leading-gap exclusion in unitary 1D crossing.

use super::blocks::{BlockError, CrossingParity, CrossingTable};
use super::sdp::{
    AffinePolynomialMatrix, GramPair, PmpError, PolynomialMatrix, PolynomialMatrixProgram,
};
use num_rational::BigRational as Q;
use num_traits::{One, Zero};
use thiserror::Error;

/// Certified crossing-functional data for identical external scalars
/// of dimension `1/2`. The optimal analytic bound is not claimed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OneDimensionalGapCertificate {
    excluded_gap: Q,
}

/// A failure to verify the exact polynomial witness.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum GapCertificateError {
    #[error(transparent)]
    Polynomial(#[from] PmpError),
    #[error(transparent)]
    Block(#[from] BlockError),
    #[error("functional does not have unit normalization on the identity block")]
    IdentityNormalization,
    #[error("functional polynomial must be strictly positive at the proposed gap")]
    NoStrictMargin,
}

/// Certify that a unitary 1D correlator with external dimension `1/2`,
/// normalized identity, nonnegative OPE squares and a convergent block
/// expansion across `z=1/2` cannot have a gap of `8/3` or larger.
///
/// The antisymmetric block is `F_Δ(z) = H_Δ(z) - H_Δ(1-z)`, where
/// `H_Δ(z) = (1-z) k_Δ(z)`. On the identity, `F₀ = 1 - 2z` so
/// `α(F₀) = 1` for `α = (∂³ - ∂)/2` at `1/2`. For `Δ>0`, the chiral
/// Casimir gives `α(F_Δ) = A(Δ) k'_Δ(1/2) + B(Δ) k_Δ(1/2)`, with
/// `A = 4 Δ(Δ-1) - 5/2` and `B = 1 - 24 Δ(Δ-1)`.
///
/// The Euler integral gives `k_Δ > 0` and `k'_Δ/k_Δ ≥ (8/3)Δ`:
/// its density is the symmetric `Beta(Δ,Δ)` density tilted by the
/// increasing factor `(1-t/2)^(-Δ)`. Pairing `t` with `1-t` yields
/// `E[t] ≥ 1/2`, so convexity gives `E[t/(1-t/2)] ≥ 2/3`. The two
/// exact Gram witnesses check `A > 0` and `(8/3)Δ A + B > 0` on the
/// complete half-line `Δ ≥ 8/3`. No block truncation is used.
///
/// # Errors
/// Returns an error if a polynomial identity, Gram positivity, or the
/// strict exclusion margin fails its exact check.
pub fn certify_one_dimensional_gap() -> Result<OneDimensionalGapCertificate, GapCertificateError> {
    let identity =
        CrossingTable::one_dimensional(&Q::zero(), &ratio(1, 2), 3, CrossingParity::Antisymmetric)?;
    let first = identity.entries()[1].coefficients();
    let third = identity.entries()[3].coefficients();
    if &third[0] - &first[0] != ratio(4, 1) {
        return Err(GapCertificateError::IdentityNormalization);
    }
    let excluded_gap = ratio(8, 3);
    let casimir = [
        &excluded_gap * (&excluded_gap - Q::one()),
        &excluded_gap * ratio(2, 1) - Q::one(),
        Q::one(),
    ];
    let a = [
        &casimir[0] * ratio(4, 1) - ratio(5, 2),
        &casimir[1] * ratio(4, 1),
        ratio(4, 1),
    ];
    let b = [
        Q::one() - &casimir[0] * ratio(24, 1),
        -&casimir[1] * ratio(24, 1),
        -ratio(24, 1),
    ];
    let derivative_lower_bound = [ratio(8, 3) * &excluded_gap, ratio(8, 3)];
    let mut p: Vec<_> = b.into_iter().chain([Q::zero()]).collect();
    for (i, coefficient) in a.iter().enumerate() {
        for (j, bound) in derivative_lower_bound.iter().enumerate() {
            p[i + j] += coefficient * bound;
        }
    }
    let (a_constraint, a_witness) = scalar_certificate(&a)?;
    let (p_constraint, p_witness) = scalar_certificate(&p)?;
    let program = PolynomialMatrixProgram::new(vec![], vec![a_constraint, p_constraint])?;
    program.verify(&[], &[a_witness, p_witness])?;
    if a[0] <= Q::zero() || p[0] <= Q::zero() {
        return Err(GapCertificateError::NoStrictMargin);
    }
    Ok(OneDimensionalGapCertificate { excluded_gap })
}

impl OneDimensionalGapCertificate {
    /// A rigorous upper bound in this setup (indeed, a non-strict gap at
    /// exactly the returned value is excluded as well).
    pub fn excluded_gap(&self) -> &Q {
        &self.excluded_gap
    }
}

fn scalar_certificate(
    coefficients: &[Q],
) -> Result<(AffinePolynomialMatrix, GramPair<Q>), PmpError> {
    let polynomial =
        PolynomialMatrix::new(1, coefficients.iter().cloned().map(|c| vec![c]).collect())?;
    let constraint = AffinePolynomialMatrix::new(polynomial, vec![])?;
    let diagonal_gram = |offset: usize| {
        let diagonal = coefficients.iter().skip(offset).step_by(2);
        let n = diagonal.len();
        let mut matrix = vec![Q::zero(); n * n];
        for (i, c) in diagonal.enumerate() {
            matrix[i * n + i] = c.clone();
        }
        matrix
    };
    Ok((
        constraint,
        GramPair {
            unweighted: diagonal_gram(0),
            weighted: diagonal_gram(1),
        },
    ))
}

fn ratio(numerator: i32, denominator: i32) -> Q {
    Q::new(numerator.into(), denominator.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polynomial_program_certifies_a_continuum_scalar_gap() {
        let certificate = certify_one_dimensional_gap().unwrap();
        assert_eq!(*certificate.excluded_gap(), ratio(8, 3));
    }

    #[test]
    fn chiral_crossing_jet_matches_the_functional_polynomials() {
        for delta in [ratio(2, 1), ratio(8, 3), ratio(7, 2)] {
            let table = CrossingTable::one_dimensional(
                &delta,
                &ratio(1, 2),
                3,
                CrossingParity::Antisymmetric,
            )
            .unwrap();
            let first = table.entries()[1].coefficients();
            let third = table.entries()[3].coefficients();
            let c = &delta * (&delta - Q::one());
            assert_eq!(
                (&third[0] - &first[0]) / ratio(4, 1),
                Q::one() - &c * ratio(24, 1)
            );
            assert_eq!(
                (&third[2] - &first[2]) / ratio(4, 1),
                c * ratio(4, 1) - ratio(5, 2)
            );
        }
    }
}
