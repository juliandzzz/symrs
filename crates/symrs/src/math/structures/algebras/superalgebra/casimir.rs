use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Expr;

use super::{
    EnvelopingAlgebra, LieSuperalgebra, PbwPolynomial, SuperalgebraError,
    pbw::{Bracket, accumulate_polynomial},
};
use crate::math::SymbolicExprMatrix;

impl EnvelopingAlgebra {
    /// Basis F, H, E with the defining trace normalization.
    pub fn sl2() -> Self {
        Self::from_lie_superalgebra(&standard_sl(2)).expect("ordinary sl2 satisfies Jacobi")
    }

    /// Basis of lower matrix units, two Cartan elements, then upper matrix units.
    pub fn sl3() -> Self {
        Self::from_lie_superalgebra(&standard_sl(3)).expect("ordinary sl3 satisfies Jacobi")
    }

    /// Basis X,Y,Z with [X,Y]=Z, [Y,Z]=X, [Z,X]=Y.
    pub fn so3() -> Self {
        Self::new(three_generator_structure(true)).expect("cyclic Lie algebra")
    }

    /// Basis X,Y,Z with [X,Y]=Z and Z central.
    pub fn heisenberg() -> Self {
        Self::new(three_generator_structure(false)).expect("Heisenberg Lie algebra")
    }

    /// Quadratic Casimir of an ordinary Lie algebra for a symmetric invariant
    /// nondegenerate form. The inverse Gram tensor is normal ordered by PBW.
    pub fn quadratic_casimir(
        &self,
        gram: &[Vec<BigRational>],
    ) -> Result<PbwPolynomial, SuperalgebraError> {
        self.check_invariant_form(gram)?;
        let inverse = inverse_rational(gram)?;
        let mut polynomial = BTreeMap::new();
        for (i, row) in inverse.iter().enumerate() {
            for (j, coefficient) in row.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
                accumulate_polynomial(&mut polynomial, self.pbw_reduce(&[i, j])?, coefficient);
            }
        }
        Ok(polynomial)
    }

    /// The trace Casimir for the canonical sl2/sl3 basis or the cyclic so3 Casimir.
    pub fn canonical_quadratic_casimir(&self) -> Result<PbwPolynomial, SuperalgebraError> {
        if self == &Self::so3() {
            return self.quadratic_casimir(
                &(0..3)
                    .map(|i| (0..3).map(|j| integer(i64::from(i == j))).collect())
                    .collect::<Vec<_>>(),
            );
        }
        let n = match self.dimension() {
            3 => 2,
            8 => 3,
            _ => {
                return Err(SuperalgebraError::Invalid(
                    "no canonical quadratic Casimir for this basis",
                ));
            }
        };
        let basis = standard_sl(n);
        let algebra = Self::from_lie_superalgebra(&basis)?;
        if self != &algebra {
            return Err(SuperalgebraError::Invalid("expected canonical sl basis"));
        }
        self.quadratic_casimir(&basis.trace_gram())
    }

    /// Cubic Casimir of the canonical sl3 basis, from the symmetrized
    /// invariant tensor Tr(XYZ) and its trace-dual basis.
    pub fn sl3_cubic_casimir(&self) -> Result<PbwPolynomial, SuperalgebraError> {
        let realization = standard_sl(3);
        let algebra = Self::from_lie_superalgebra(&realization)?;
        if self != &algebra {
            return Err(SuperalgebraError::Invalid(
                "cubic trace construction expects canonical sl3 basis",
            ));
        }
        let dual: Vec<PbwPolynomial> = inverse_rational(&realization.trace_gram())?
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .enumerate()
                    .filter(|(_, x)| !x.is_zero())
                    .map(|(i, x)| (vec![i], x))
                    .collect()
            })
            .collect();
        let mut result = BTreeMap::new();
        for (a, dual_a) in dual.iter().enumerate() {
            for (b, dual_b) in dual.iter().enumerate() {
                let xy = self.pbw_multiply(dual_a, dual_b)?;
                for (c, dual_c) in dual.iter().enumerate() {
                    let trace = realization.symmetrized_triple_trace(a, b, c);
                    if trace != 0 {
                        let coefficient = BigRational::new(trace.into(), 2.into());
                        accumulate_polynomial(
                            &mut result,
                            self.pbw_multiply(&xy, dual_c)?,
                            &coefficient,
                        );
                    }
                }
            }
        }
        Ok(result)
    }

    fn check_invariant_form(&self, gram: &[Vec<BigRational>]) -> Result<(), SuperalgebraError> {
        let n = self.dimension();
        if gram.len() != n || gram.iter().any(|row| row.len() != n) || !self.is_purely_even() {
            return Err(SuperalgebraError::Invalid(
                "invalid Gram shape or non-even Lie algebra",
            ));
        }
        for i in 0..n {
            for j in 0..n {
                if gram[i][j] != gram[j][i] {
                    return Err(SuperalgebraError::Invalid("non-symmetric Gram form"));
                }
                for k in 0..n {
                    let left: BigRational = self
                        .bracket(i, j)
                        .iter()
                        .map(|(&l, x)| x * &gram[l][k])
                        .sum();
                    let right: BigRational = self
                        .bracket(j, k)
                        .iter()
                        .map(|(&l, x)| x * &gram[i][l])
                        .sum();
                    if left != right {
                        return Err(SuperalgebraError::Invalid("non-invariant Gram form"));
                    }
                }
            }
        }
        Ok(())
    }
}

fn standard_sl(n: usize) -> LieSuperalgebra {
    LieSuperalgebra::sl(n, 0).expect("fixed special linear rank")
}

fn three_generator_structure(cyclic: bool) -> Vec<Vec<Bracket>> {
    let mut structure = vec![vec![BTreeMap::new(); 3]; 3];
    for (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        .into_iter()
        .take(if cyclic { 3 } else { 1 })
    {
        structure[a][b].insert(c, BigRational::one());
        structure[b][a].insert(c, -BigRational::one());
    }
    structure
}

fn inverse_rational(gram: &[Vec<BigRational>]) -> Result<Vec<Vec<BigRational>>, SuperalgebraError> {
    if gram.is_empty() {
        return Ok(Vec::new());
    }
    let matrix = SymbolicExprMatrix::from_rows(
        gram.iter()
            .map(|row| {
                row.iter()
                    .cloned()
                    .map(Expr::from_normalized_rational)
                    .collect()
            })
            .collect(),
    )?;
    let inverse = matrix.inverse()?;
    Ok((0..gram.len())
        .map(|i| {
            (0..gram.len())
                .map(|j| {
                    inverse[(i, j)]
                        .as_rational()
                        .expect("rational inverse")
                        .clone()
                })
                .collect()
        })
        .collect())
}

fn integer(i: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_casimirs_and_sl3_cubic_are_central() {
        for algebra in [
            EnvelopingAlgebra::sl2(),
            EnvelopingAlgebra::sl3(),
            EnvelopingAlgebra::so3(),
        ] {
            let polynomial = algebra.canonical_quadratic_casimir().unwrap();
            assert!(algebra.verify_center(&polynomial).unwrap());
            assert!(polynomial.keys().any(|word| word.len() == 2));
        }
        let sl3 = EnvelopingAlgebra::sl3();
        let cubic = sl3.sl3_cubic_casimir().unwrap();
        assert!(sl3.verify_center(&cubic).unwrap());
        assert!(cubic.keys().any(|word| word.len() == 3));
        let projection = sl3.harish_chandra_projection(&cubic, &[3, 4]).unwrap();
        assert!(projection.keys().any(|word| word.len() == 3));
    }

    #[test]
    fn pbw_association_resolves_overlaps_and_odd_squares() {
        let algebra = EnvelopingAlgebra::heisenberg();
        assert_eq!(
            algebra.pbw_reduce(&[1, 0]).unwrap(),
            BTreeMap::from([(vec![0, 1], integer(1)), (vec![2], integer(-1))])
        );
        assert!(
            algebra
                .verify_center(&BTreeMap::from([(vec![2], integer(1))]))
                .unwrap()
        );
        assert!(
            algebra
                .verify_associativity_on(&[vec![0], vec![1], vec![2], vec![1, 0]])
                .unwrap()
        );
        let gl = LieSuperalgebra::gl(1, 1).unwrap();
        let superalgebra = EnvelopingAlgebra::from_lie_superalgebra(&gl).unwrap();
        assert!(superalgebra.pbw_reduce(&[1, 1]).unwrap().is_empty());
        assert!(
            superalgebra
                .verify_associativity_on(&[vec![0], vec![1], vec![2], vec![3]])
                .unwrap()
        );
    }
}
