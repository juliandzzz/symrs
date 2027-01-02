//! Certified Perron roots of the regular fusion matrices.

use std::{cmp::Ordering, collections::HashMap, fmt::Display};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::RealAlgebraicLimits;
use symrs::{Expr, RealAlgebraic, ln, real_roots, sqrt};
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension, AlgebraicRoot};
use symrs_algebra::factorization::FactorizationOutcome;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::linear::{CanonicalRing, charpoly};
use symrs_algebra::{Polynomial, factor_univariate_polynomial};

use super::exact_expr::expr_zero_status;
use super::{FusionRing, expr_simplify};
use crate::topological_order::error::{Result, TopologicalOrderError};

impl FusionRing {
    /// Exact positive Perron–Frobenius dimensions, in object-index order.
    pub fn quantum_dimensions(&self) -> Result<Vec<Expr>> {
        let mut spectra: HashMap<Vec<BigInt>, Expr> = HashMap::new();
        let values = (0..self.rank())
            .map(|a| {
                let characteristic = characteristic_polynomial(&self.exact_fusion_matrix(a)?)?;
                match spectra.entry(characteristic) {
                    std::collections::hash_map::Entry::Occupied(entry) => Ok(entry.get().clone()),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let value = PerronRoot::isolate(entry.key())?.into_expr()?;
                        Ok(entry.insert(value).clone())
                    }
                }
            })
            .collect::<Result<Vec<Expr>>>()?;
        self.verify_character(&values)?;
        Ok(values)
    }

    /// Sum of the squared quantum dimensions.
    pub fn total_quantum_dimension_squared(&self) -> Result<Expr> {
        let values = self.quantum_dimensions()?;
        Ok(expr_simplify(&Expr::add(
            values.into_iter().map(|d| &d * &d),
        )))
    }

    /// Positive square root of the total squared dimension.
    pub fn total_quantum_dimension(&self) -> Result<Expr> {
        Ok(expr_simplify(&sqrt(
            self.total_quantum_dimension_squared()?,
        )))
    }

    /// Topological entanglement entropy `ln D`.
    pub fn topological_entanglement_entropy(&self) -> Result<Expr> {
        Ok(expr_simplify(&ln(self.total_quantum_dimension()?)))
    }

    pub(super) fn object_dimension(&self, a: usize) -> Result<Expr> {
        PerronRoot::isolate(&characteristic_polynomial(&self.exact_fusion_matrix(a)?)?)?.into_expr()
    }

    fn verify_character(&self, values: &[Expr]) -> Result<()> {
        for a in 0..self.rank() {
            for b in 0..self.rank() {
                let fusion = Expr::add(
                    self.rules[a][b]
                        .iter()
                        .map(|&(c, n)| Expr::integer(n) * &values[c]),
                );
                match expr_zero_status(&(&values[a] * &values[b] - fusion)) {
                    Some(true) => (),
                    Some(false) => return Err(character_failure(a, b)),
                    None => return self.verify_in_common_field(),
                }
            }
            match expr_zero_status(&(&values[a] - &values[self.dual(a)])) {
                Some(true) => (),
                Some(false) => {
                    return Err(algebra_error(format!(
                        "dual quantum dimensions disagree at {a}"
                    )));
                }
                None => return self.verify_in_common_field(),
            }
        }
        Ok(())
    }

    fn verify_in_common_field(&self) -> Result<()> {
        // The strictly positive sum of right fusion matrices commutes with every left
        // fusion matrix. Thus its positive PF line is a common PF line. The polynomial
        // spectral projector supplies that line without combining unrelated Root nodes.
        let rank = self.rank();
        let right = DenseMatrix::from_fn(rank, rank, |a, c| {
            (0..rank).map(|x| BigInt::from(self.n(a, x, c))).sum()
        })?;
        if right.as_slice().iter().any(Zero::is_zero) {
            return Err(algebra_error(
                "right regular Perron matrix is not strictly positive",
            ));
        }
        let characteristic = characteristic_polynomial(&right)?;
        let root = PerronRoot::isolate(&characteristic)?.algebraic_root()?;
        let field = AlgebraicExtension::from_root(&root);
        let projected = project_vacuum(&right, &characteristic, &field)?;
        let values = projected
            .iter()
            .map(|v| v.div(&projected[0]).map_err(algebra_error))
            .collect::<Result<Vec<_>>>()?;
        for a in 0..rank {
            for b in 0..rank {
                let mut fusion = field.zero();
                for &(c, n) in &self.rules[a][b] {
                    let term = values[c]
                        .mul(&field.from_rational(BigRational::from_integer(n.into())))
                        .map_err(algebra_error)?;
                    fusion = fusion.add(&term).map_err(algebra_error)?;
                }
                if values[a].mul(&values[b]).map_err(algebra_error)? != fusion {
                    return Err(character_failure(a, b));
                }
            }
            if values[a] != values[self.dual(a)] {
                return Err(algebra_error(format!(
                    "dual quantum dimensions disagree at {a}"
                )));
            }
        }
        Ok(())
    }

    fn exact_fusion_matrix(&self, a: usize) -> Result<DenseMatrix<BigInt>> {
        DenseMatrix::from_fn(self.rank(), self.rank(), |b, c| {
            BigInt::from(self.n(a, b, c))
        })
        .map_err(TopologicalOrderError::from)
    }
}

fn project_vacuum(
    matrix: &DenseMatrix<BigInt>,
    characteristic: &[BigInt],
    field: &AlgebraicExtension,
) -> Result<Vec<AlgExtElem>> {
    let rank = matrix.rows();
    let mut vector = vec![field.zero(); rank];
    vector[0] = field.one();
    let mut coefficient = field.one();
    for rational in &characteristic[1..rank] {
        // Horner evaluation of χ(T)/(t − α) at T, via synthetic division in Q(α).
        coefficient = coefficient
            .mul(&field.generator())
            .and_then(|value| {
                value.add(&field.from_rational(BigRational::from_integer(rational.clone())))
            })
            .map_err(algebra_error)?;
        vector = (0..rank)
            .map(|i| {
                let mut sum = if i == 0 {
                    coefficient.clone()
                } else {
                    field.zero()
                };
                for (j, value) in vector.iter().enumerate() {
                    let scalar =
                        field.from_rational(BigRational::from_integer(matrix[(i, j)].clone()));
                    sum = sum
                        .add(&value.mul(&scalar).map_err(algebra_error)?)
                        .map_err(algebra_error)?;
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>>>()?;
    }
    Ok(vector)
}

fn characteristic_polynomial(matrix: &DenseMatrix<BigInt>) -> Result<Vec<BigInt>> {
    charpoly::characteristic_polynomial_with(&CanonicalRing, matrix)?
        .ok_or_else(|| algebra_error("expected a square fusion matrix"))
}

struct PerronRoot {
    value: RealAlgebraic,
    index: usize,
}

impl PerronRoot {
    fn isolate(coefficients: &[BigInt]) -> Result<Self> {
        let t = Expr::symbol("t");
        let expression = coefficients.iter().fold(Expr::integer(0), |sum, c| {
            sum * &t + Expr::integer(c.clone())
        });
        let polynomial = Polynomial::from_expr(&expression).map_err(algebra_error)?;
        let outcome = factor_univariate_polynomial(&polynomial).map_err(algebra_error)?;
        let FactorizationOutcome::Complete(factorization) = outcome else {
            return Err(algebra_error(format!(
                "could not factor fusion characteristic polynomial: {outcome:?}"
            )));
        };
        let mut greatest: Option<Self> = None;
        for factor in factorization.factors() {
            let mut roots = real_roots(factor.polynomial()).map_err(algebra_error)?;
            if let Some(value) = roots.pop() {
                if let Some(old) = &greatest
                    && value.compare(&old.value).map_err(algebra_error)? != Ordering::Greater
                {
                    continue;
                }
                greatest = Some(Self {
                    value,
                    index: roots.len(),
                });
            }
        }
        let root = greatest.ok_or_else(|| algebra_error("fusion matrix has no real eigenvalue"))?;
        if root
            .value
            .compare_rational_with_limits(&BigRational::zero(), RealAlgebraicLimits::default())
            .map_err(algebra_error)?
            != Ordering::Greater
        {
            return Err(algebra_error(
                "fusion matrix has no positive real eigenvalue",
            ));
        }
        Ok(root)
    }

    fn into_expr(self) -> Result<Expr> {
        if let Some(value) = self.value.exact_rational() {
            return Ok(Expr::from_normalized_rational(value));
        }
        let coefficients = self.coefficients();
        if let [constant, linear, _] = coefficients.as_slice() {
            let discriminant = linear * linear - constant * BigInt::from(4);
            debug_assert!(discriminant.is_positive());
            let root = sqrt(Expr::from_normalized_rational(discriminant));
            return Ok(expr_simplify(
                &((Expr::from_normalized_rational(-linear) + root)
                    * Expr::rational(1, 2).expect("nonzero constant denominator")),
            ));
        }
        Ok(self.algebraic_root()?.to_expr())
    }

    fn algebraic_root(&self) -> Result<AlgebraicRoot> {
        AlgebraicRoot::new(self.coefficients(), self.index).map_err(algebra_error)
    }

    fn coefficients(&self) -> Vec<BigRational> {
        let terms = self.value.defining_polynomial().terms();
        let mut coefficients = vec![
            BigRational::zero();
            terms
                .clone()
                .map(|(power, _)| power.first().copied().unwrap_or(0) as usize)
                .max()
                .unwrap_or(0)
                + 1
        ];
        for (power, coefficient) in terms {
            coefficients[power.first().copied().unwrap_or(0) as usize] = coefficient.clone();
        }
        coefficients
    }
}

fn character_failure(a: usize, b: usize) -> TopologicalOrderError {
    algebra_error(format!(
        "Perron dimensions do not satisfy the fusion character at ({a}, {b})"
    ))
}

fn algebra_error(error: impl Display) -> TopologicalOrderError {
    TopologicalOrderError::AlgebraFailure {
        detail: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topological_order::fusion::fibonacci_ring;

    #[test]
    fn perron_projection_uses_descending_characteristic_coefficients() {
        let ring = fibonacci_ring().unwrap();
        ring.verify_in_common_field().unwrap();
        let matrix = ring.exact_fusion_matrix(1).unwrap();
        assert_eq!(
            characteristic_polynomial(&matrix).unwrap(),
            [BigInt::from(1), BigInt::from(-1), BigInt::from(-1)]
        );
    }

    #[test]
    fn cancelled_spectrum_is_not_a_factorization_failure() {
        let ring = fibonacci_ring().unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || ring.quantum_dimensions());
        assert!(matches!(result, Err(TopologicalOrderError::Cancelled(_))));
    }
}
