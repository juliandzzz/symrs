//! Newspaces by degeneracy traces, and certified Hecke decompositions.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::{FactorizationOutcome, Symbol, UniPolynomial, factor_univariate_polynomial};

use super::geometry::Matrix;
use super::linear::{Subspace, characteristic_polynomial, check_shape, dense, multiply};
use super::{ModularSymbolSign, ModularSymbols, add_polynomial};
use crate::{AntError, Result};

/// One rational newform component, certified by a separating Hecke operator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewformComponent {
    eigenpolynomial: UniPolynomial,
    basis: DenseMatrix<BigRational>,
}

impl NewformComponent {
    /// The monic irreducible polynomial of the separating Hecke eigenvalue.
    #[must_use]
    pub const fn eigenpolynomial(&self) -> &UniPolynomial {
        &self.eigenpolynomial
    }

    /// A basis of the component, with one row per vector in Manin quotient coordinates.
    #[must_use]
    pub const fn basis(&self) -> &DenseMatrix<BigRational> {
        &self.basis
    }
}

impl ModularSymbols {
    /// A basis of the new cuspidal subspace, in Manin quotient coordinates.
    ///
    /// # Errors
    /// Returns an error if constructing the lower-level trace maps or taking their
    /// common kernel exceeds the configured limits.
    pub fn newspace_basis(&self) -> Result<DenseMatrix<BigRational>> {
        Ok(multiply(self.newspace()?.basis(), self.cuspidal_basis()))
    }

    /// Decomposes the newspace using a linear combination of prime Hecke operators,
    /// specified as `(prime, coefficient)` pairs. A square-free characteristic
    /// polynomial certifies that its irreducible factors are precisely the rational
    /// newform components.
    ///
    /// # Errors
    /// Returns an error at full sign (which contains both copies), for a combination
    /// that does not separate the newforms and their Galois conjugates, for an empty
    /// combination or nonprime index, or if the work bounds are exceeded.
    pub fn newform_decomposition(&self, separator: &[(u64, i64)]) -> Result<Vec<NewformComponent>> {
        if self.sign == ModularSymbolSign::Full {
            return Err(AntError::Unsupported(
                "newform decomposition requires a reflection sign",
            ));
        }
        let hecke = self.hecke_combination(separator)?;
        let newspace = self.newspace()?;
        let action = newspace.restrict(&hecke);
        let polynomial = characteristic_polynomial(&action, self.limits.normal_forms)?;
        let factors = irreducible_factors(&polynomial)?;
        let new_basis = multiply(newspace.basis(), self.cuspidal_basis());
        factors
            .into_iter()
            .map(|eigenpolynomial| {
                let primary = Subspace::kernel(
                    &evaluate(&eigenpolynomial, &action),
                    self.limits.normal_forms,
                )?;
                assert_eq!(Some(primary.basis().rows()), eigenpolynomial.degree());
                let basis = multiply(primary.basis(), &new_basis);
                Ok(NewformComponent {
                    eigenpolynomial,
                    basis,
                })
            })
            .collect()
    }

    fn hecke_combination(&self, terms: &[(u64, i64)]) -> Result<DenseMatrix<BigRational>> {
        if terms.is_empty() {
            return Err(AntError::InvalidInput(
                "a Hecke separator requires at least one term",
            ));
        }
        let size = self.cuspidal_basis().rows();
        let mut combination = dense(size, size, |_, _| BigRational::zero());
        for &(prime, coefficient) in terms {
            let action = self.cuspidal_hecke_matrix(prime)?;
            let scale = BigInt::from(coefficient);
            for i in 0..size {
                for j in 0..size {
                    combination[(i, j)] += &action[(i, j)] * &scale;
                }
            }
        }
        Ok(combination)
    }

    fn newspace(&self) -> Result<Subspace> {
        let mut traces = Vec::new();
        let mut width: usize = 0;
        let height = self.cuspidal_basis().rows();
        for &(prime, _) in self.level.prime_powers() {
            let lower = Self::new(
                self.level.number() / prime,
                self.degree as u32 + 2,
                self.sign,
                self.limits,
            )?;
            width = lower
                .dimension()
                .checked_mul(2)
                .and_then(|size| width.checked_add(size))
                .ok_or(AntError::ResourceLimit("modular-symbol degeneracy traces"))?;
            check_shape(self.limits.normal_forms, height, width)?;
            traces.push(self.degeneracy_traces(&lower, prime));
        }
        let map = DenseMatrix::new(
            height,
            width,
            (0..height)
                .flat_map(|i| {
                    traces
                        .iter()
                        .flatten()
                        .flat_map(move |trace| super::linear::row(trace, i).iter().cloned())
                })
                .collect(),
        )
        .expect("concatenated degeneracy map has the checked shape");
        Subspace::kernel(&map, self.limits.normal_forms)
    }

    fn degeneracy_traces(&self, lower: &Self, prime: u64) -> [DenseMatrix<BigRational>; 2] {
        let forget = self.map_quotient(lower, |coset, monomial, chain| {
            let target = lower
                .line
                .index(self.line.residues(coset))
                .expect("primitivity descends to lower level");
            chain[target * lower.width() + monomial] += 1;
        });
        let scale = self.map_quotient(lower, |coset, monomial, chain| {
            let g = Matrix::new(self.line.lift(coset));
            let scaled = Matrix::new([prime, 0, 0, 1]).multiply(&g);
            for edge in scaled.farey_edges() {
                let target = lower
                    .line
                    .integral_index(edge.bottom_row())
                    .expect("unimodular edge is primitive");
                let transport = edge
                    .adjugate()
                    .multiply(&scaled)
                    .symmetric_power(self.degree);
                add_polynomial(chain, target * lower.width(), &transport[monomial]);
            }
        });
        [
            multiply(self.cuspidal_basis(), &forget),
            multiply(self.cuspidal_basis(), &scale),
        ]
    }
}

fn irreducible_factors(polynomial: &UniPolynomial) -> Result<Vec<UniPolynomial>> {
    let degree = polynomial
        .degree()
        .expect("characteristic polynomial is monic");
    if degree == 0 {
        return Ok(Vec::new());
    }
    if polynomial.gcd(&polynomial.derivative()) != UniPolynomial::one() {
        return Err(AntError::Unsupported(
            "Hecke operator does not separate the newforms",
        ));
    }
    let variable = Symbol::new("symrs::modular_symbols_hecke");
    let factors = match factor_univariate_polynomial(&polynomial.to_polynomial(&variable)) {
        Ok(FactorizationOutcome::Complete(factors)) => factors,
        Ok(FactorizationOutcome::ResourceExhausted(_)) => {
            return Err(AntError::ResourceLimit(
                "modular-symbol Hecke factorization",
            ));
        }
        _ => {
            return Err(AntError::Arithmetic(
                "modular-symbol Hecke factorization failed",
            ));
        }
    };
    factors
        .factors()
        .iter()
        .map(|factor| {
            UniPolynomial::from_polynomial(factor.polynomial(), &variable, degree).map_err(|_| {
                AntError::Arithmetic(
                    "modular-symbol Hecke factor has an invalid degree or variable",
                )
            })
        })
        .collect()
}

fn evaluate(
    polynomial: &UniPolynomial,
    matrix: &DenseMatrix<BigRational>,
) -> DenseMatrix<BigRational> {
    polynomial.coefficients().iter().rev().fold(
        dense(matrix.rows(), matrix.cols(), |_, _| BigRational::zero()),
        |acc, coefficient| {
            let mut product = multiply(&acc, matrix);
            for i in 0..matrix.rows() {
                product[(i, i)] += coefficient;
            }
            product
        },
    )
}
