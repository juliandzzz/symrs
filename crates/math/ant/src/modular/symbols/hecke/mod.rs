//! Prime Hecke operators from Merel’s Heilbronn matrices.

use num_integer::Integer;
use num_rational::BigRational;
use symrs_algebra::UniPolynomial;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::modular::number_theory::is_prime_u64;

use super::geometry::Matrix;
use super::linear::characteristic_polynomial;
use super::{ModularSymbols, add_polynomial};
use crate::{AntError, Result};

impl ModularSymbols {
    /// Gives `T_p` on the Manin quotient for `p ∤ N`, or `U_p` for `p | N`.
    ///
    /// # Errors
    /// Returns an error for a composite index, an index below two, or a prime
    /// over the configured bound.
    pub fn hecke_matrix(&self, prime: u64) -> Result<DenseMatrix<BigRational>> {
        if prime > self.limits.max_hecke_prime {
            return Err(AntError::ResourceLimit("modular-symbol Hecke prime"));
        }
        if !is_prime_u64(prime) {
            return Err(AntError::NotPrime(prime));
        }
        let actions: Vec<_> = heilbronn(prime)
            .into_iter()
            .map(|matrix| {
                let coefficients = matrix.adjugate().symmetric_power(self.degree);
                (matrix, coefficients)
            })
            .collect();
        Ok(self.map_quotient(self, |coset, monomial, chain| {
            let row = self.line.residues(coset);
            for (matrix, coefficients) in &actions {
                // At a bad prime the nonprimitive images are precisely the omitted coset.
                if let Some(target) = self.line.integral_index(matrix.right_row(row)) {
                    add_polynomial(chain, target * self.width(), &coefficients[monomial]);
                }
            }
        }))
    }

    /// Gives `T_p` (or `U_p`) in the basis returned by [`Self::cuspidal_basis`].
    ///
    /// # Errors
    /// Returns an error under the same conditions as [`Self::hecke_matrix`].
    pub fn cuspidal_hecke_matrix(&self, prime: u64) -> Result<DenseMatrix<BigRational>> {
        Ok(self.cuspidal.restrict(&self.hecke_matrix(prime)?))
    }

    /// Gives the exact characteristic polynomial of `T_p` (or `U_p`) on the cusp space.
    ///
    /// # Errors
    /// Returns an error if the operator or characteristic polynomial exceeds its bounds,
    /// or if the index is not prime.
    pub fn cuspidal_hecke_polynomial(&self, prime: u64) -> Result<UniPolynomial> {
        characteristic_polynomial(
            &self.cuspidal_hecke_matrix(prime)?,
            self.limits.normal_forms,
        )
    }
}

fn heilbronn(p: u64) -> Vec<Matrix> {
    // For a>b≥0 and d>c≥0, write u=a−b and v=d−c; then uv+uc+vb=p.
    let mut result = Vec::new();
    for u in 1..=p {
        for v in 1..=p / u {
            let remainder = p - u * v;
            let bezout = i128::from(v).extended_gcd(&i128::from(u));
            if bezout.gcd != 1 {
                continue;
            }
            let inverse =
                u128::try_from(bezout.x.rem_euclid(i128::from(u))).expect("nonnegative residue");
            let first_b = u64::try_from((u128::from(remainder) * inverse) % u128::from(u))
                .expect("b residue fits u64");
            for b in std::iter::successors(Some(first_b), |b| b.checked_add(u))
                .take_while(|&b| b <= remainder / v)
            {
                let c = (remainder - v * b) / u;
                result.push(Matrix::new([b + u, b, c, c + v]));
            }
        }
    }
    result
}
