//! Formal block diagonalization about a Hamiltonian in its supplied eigenbasis.

use std::collections::BTreeMap;

use symrs::SymbolicExprMatrix;
use symrs::math::{SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource};
use symrs_core::{BudgetExceeded, DomainCondition, Expr, ExprError, WorkGuard};
use thiserror::Error;

/// Coefficients in a formal parameter λ, with no numerical convergence claim.
/// Matrix coefficients share the domain returned by [`Self::domain_conditions`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchriefferWolff {
    generators: [SymbolicExprMatrix; 2],
    effective: [SymbolicExprMatrix; 4],
    conditions: Vec<DomainCondition>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SchriefferWolffError {
    #[error("energies, block labels, and square perturbation matrix must have the same size")]
    DimensionMismatch,
    #[error("eigenbasis states {row} and {column} in different blocks have zero energy gap")]
    ResonantBlocks { row: usize, column: usize },
    #[error(transparent)]
    Scalar(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Block diagonalizes H₀ + λV in the supplied H₀ eigenbasis. Equal labels
/// define one block, in which degeneracy is allowed. The convention is
/// eˢ(H₀ + λV)e⁻ˢ, with S block-off-diagonal and S = λS₁ + λ²S₂ + … .
/// The returned block-diagonal coefficients are complete through λ³:
/// `[S₃,H₀]` is off-block and cannot contribute to them. For real energies and
/// Hermitian V the generators are anti-Hermitian; the formal algorithm also
/// accepts non-Hermitian input as a similarity, not a unitary transformation.
///
/// # Errors
/// Rejects mismatched dimensions, exactly vanishing cross-block gaps, or
/// exceeded arithmetic limits. Undecided gaps remain as nonzero conditions.
pub fn schrieffer_wolff(
    energies: &[Expr],
    v: &SymbolicExprMatrix,
    blocks: &[usize],
    limits: SymbolicMatrixLimits,
) -> Result<SchriefferWolff, SchriefferWolffError> {
    let size = energies.len();
    if blocks.len() != size || v.shape() != (size, size) {
        return Err(SchriefferWolffError::DimensionMismatch);
    }
    let h0 = SymbolicExprMatrix::from_triplets_with_limits(
        size,
        size,
        energies.iter().cloned().enumerate().map(|(i, e)| (i, i, e)),
        limits,
    )?;
    let inverse_gaps = cross_block_gaps(energies, blocks, limits)?;
    let conditions = expansion_conditions(&h0, v, &inverse_gaps, limits)?;
    let v_diag = block_part(v, blocks, true, limits)?;
    let v_off = block_part(v, blocks, false, limits)?;
    let s1 = solve_generator(&v_off, &inverse_gaps, limits)?;

    // Substitute [S₁,H₀] = −Voff before collecting the quadratic BCH source.
    let c1 = commutator(&s1, &v_off, limits)?;
    let half = Expr::rational(1, 2).expect("nonzero constant denominator");
    let r2 =
        commutator(&s1, &v_diag, limits)?.add_with_limits(&scale(&c1, &half, limits)?, limits)?;
    let s2 = solve_generator(
        &block_part(&r2, blocks, false, limits)?,
        &inverse_gaps,
        limits,
    )?;
    let h2 = block_part(&r2, blocks, true, limits)?;

    // Substitute [S₂,H₀] = −off(R₂) in the cubic BCH source and take its
    // block-diagonal part: diag(½[S₂,Voff] + ¹⁄₁₂[S₁,off([S₁,Voff])]).
    let c3 = commutator(&s2, &v_off, limits)?;
    let nested = commutator(&s1, &block_part(&c1, blocks, false, limits)?, limits)?;
    let twelfth = Expr::rational(1, 12).expect("nonzero constant denominator");
    let h3 = block_part(
        &scale(&c3, &half, limits)?.add_with_limits(&scale(&nested, &twelfth, limits)?, limits)?,
        blocks,
        true,
        limits,
    )?;
    Ok(SchriefferWolff {
        generators: [s1, s2],
        effective: [h0, v_diag, h2, h3],
        conditions,
    })
}

impl SchriefferWolff {
    /// `[S₁, S₂]`, in the zero block-diagonal gauge.
    pub fn generators(&self) -> &[SymbolicExprMatrix; 2] {
        &self.generators
    }

    /// `[H_eff,0, H_eff,1, H_eff,2, H_eff,3]` in the original basis ordering.
    pub fn effective(&self) -> &[SymbolicExprMatrix; 4] {
        &self.effective
    }

    /// Input restrictions and the nonzero cross-block gaps for this expansion.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }
}

fn cross_block_gaps(
    energies: &[Expr],
    blocks: &[usize],
    limits: SymbolicMatrixLimits,
) -> Result<BTreeMap<(usize, usize), Expr>, SchriefferWolffError> {
    let mut inverse_gaps = BTreeMap::new();
    let mut operations = WorkGuard::with_limit(Some(limits.max_scalar_operations));
    for (row, left) in energies.iter().enumerate() {
        for (column, right) in energies.iter().enumerate().skip(row + 1) {
            if blocks[row] == blocks[column] {
                continue;
            }
            operations.tick().map_err(|error| match error {
                BudgetExceeded::Cancelled(reason) => SymbolicMatrixError::Cancelled(reason),
                BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => {
                    SymbolicMatrixError::ResourceLimit {
                        resource: SymbolicMatrixResource::ScalarOperations,
                        limit: limits.max_scalar_operations,
                    }
                }
            })?;
            let inv = match (left - right).pow_i64(-1) {
                Err(ExprError::UndefinedZeroPower) => {
                    return Err(SchriefferWolffError::ResonantBlocks { row, column });
                }
                other => other?,
            };
            inverse_gaps.insert((row, column), inv);
        }
    }
    Ok(inverse_gaps)
}

fn expansion_conditions(
    h0: &SymbolicExprMatrix,
    v: &SymbolicExprMatrix,
    inverse_gaps: &BTreeMap<(usize, usize), Expr>,
    limits: SymbolicMatrixLimits,
) -> Result<Vec<DomainCondition>, SymbolicMatrixError> {
    let mut conditions: Vec<_> = h0
        .domain_conditions()
        .iter()
        .chain(v.domain_conditions())
        .chain(inverse_gaps.values().flat_map(Expr::domain_conditions))
        .collect();
    conditions.sort_unstable();
    conditions.dedup();
    if conditions.len() > limits.max_domain_conditions {
        return Err(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::DomainConditions,
            limit: limits.max_domain_conditions,
        });
    }
    Ok(conditions.into_iter().cloned().collect())
}

fn block_part(
    source: &SymbolicExprMatrix,
    blocks: &[usize],
    diagonal: bool,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    SymbolicExprMatrix::from_triplets_with_limits(
        source.rows(),
        source.columns(),
        source
            .iter_stored()
            .filter(|&(i, j, _)| (blocks[i] == blocks[j]) == diagonal)
            .map(|(i, j, value)| (i, j, value.clone())),
        limits,
    )
}

fn solve_generator(
    source: &SymbolicExprMatrix,
    inverse_gaps: &BTreeMap<(usize, usize), Expr>,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    SymbolicExprMatrix::from_triplets_with_limits(
        source.rows(),
        source.columns(),
        source.iter_stored().map(|(i, j, value)| {
            let entry = if i < j {
                value * &inverse_gaps[&(i, j)]
            } else {
                -value * &inverse_gaps[&(j, i)]
            };
            (i, j, entry)
        }),
        limits,
    )
}

fn commutator(
    left: &SymbolicExprMatrix,
    right: &SymbolicExprMatrix,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    let lr = left.mul_with_limits(right, limits)?;
    let rl = right.mul_with_limits(left, limits)?;
    lr.add_with_limits(&scale(&rl, &Expr::integer(-1), limits)?, limits)
}

fn scale(
    source: &SymbolicExprMatrix,
    scalar: &Expr,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    SymbolicExprMatrix::from_triplets_with_limits(
        source.rows(),
        source.columns(),
        source
            .iter_stored()
            .map(|(i, j, value)| (i, j, value * scalar)),
        limits,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jaynes_cummings_blocks_have_the_symbolic_dispersive_shift() {
        let delta = Expr::symbol("Delta");
        let g = Expr::symbol("g");
        for n in [0, 3] {
            let g_n = &g * if n == 0 { 1 } else { 2 };
            let v = SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, g_n.clone()), (1, 0, g_n)])
                .unwrap();
            let sw = schrieffer_wolff(
                &[delta.clone(), Expr::integer(0)],
                &v,
                &[0, 1],
                Default::default(),
            )
            .unwrap();
            let chi = (g.pow_i64(2).unwrap() * (n + 1)).div(&delta).unwrap();
            assert_eq!(sw.effective()[2].entry(0, 0).unwrap(), chi);
            assert_eq!(sw.effective()[2].entry(1, 1).unwrap(), -chi);
            assert_eq!(sw.effective()[3].stored_entries(), 0);
            assert_eq!(sw.generators()[1].stored_entries(), 0);
            assert_eq!(
                sw.domain_conditions(),
                delta.pow_i64(-1).unwrap().domain_conditions()
            );
        }
    }

    #[test]
    fn half_filled_hubbard_has_the_symbolic_superexchange_gap() {
        let u = Expr::symbol("U");
        let t = Expr::symbol("t");
        let z = Expr::integer(0);
        // The doubles are the first block; each couples to the spin singlet only.
        let v = SymbolicExprMatrix::from_rows(vec![
            vec![z.clone(), z.clone(), -&t, t.clone()],
            vec![z.clone(), z.clone(), -&t, t.clone()],
            vec![-&t, -&t, z.clone(), z.clone()],
            vec![t.clone(), t.clone(), z.clone(), z.clone()],
        ])
        .unwrap();
        let sw = schrieffer_wolff(
            &[u.clone(), u.clone(), z.clone(), z],
            &v,
            &[1, 1, 0, 0],
            Default::default(),
        )
        .unwrap();
        let h2 = &sw.effective()[2];
        let exchange = (t.pow_i64(2).unwrap() * 4).div(&u).unwrap();
        let d = h2.entry(2, 2).unwrap();
        let x = h2.entry(2, 3).unwrap();
        assert_eq!(d, h2.entry(3, 3).unwrap());
        assert_eq!(x, h2.entry(3, 2).unwrap());
        assert!((&d + &x).is_zero());
        assert_eq!(&x - &d, exchange);
        assert_eq!(sw.effective()[3].stored_entries(), 0);
    }

    #[test]
    fn generators_cancel_off_block_terms_and_cubic_matches_direct_exponentials() {
        let energies = [0, 2, 5].map(Expr::integer);
        let v = ints([[2, 1, 2], [1, 0, 3], [2, 3, -1]]);
        let sw = schrieffer_wolff(&energies, &v, &[0, 2, 1], Default::default()).unwrap();
        let [s1, s2] = sw.generators();
        for s in [s1, s2] {
            assert_eq!(s.transpose().unwrap(), scaled(s, -1, 1));
            for i in 0..3 {
                assert!(s.entry(i, i).unwrap().is_zero());
            }
        }
        let one = SymbolicExprMatrix::identity(3).unwrap();
        let s1_square = s1.mul(s1).unwrap();
        let s1_cube = s1_square.mul(s1).unwrap();
        let mixed = s1.mul(s2).unwrap().add(&s2.mul(s1).unwrap()).unwrap();
        let exp_plus = [
            one.clone(),
            s1.clone(),
            s2.add(&scaled(&s1_square, 1, 2)).unwrap(),
            scaled(&mixed, 1, 2).add(&scaled(&s1_cube, 1, 6)).unwrap(),
        ];
        let exp_minus = [
            one,
            scaled(s1, -1, 1),
            scaled(s2, -1, 1).add(&scaled(&s1_square, 1, 2)).unwrap(),
            scaled(&mixed, 1, 2).add(&scaled(&s1_cube, -1, 6)).unwrap(),
        ];
        let h = [ints([[0, 0, 0], [0, 2, 0], [0, 0, 5]]), v];
        for n in 0..=3 {
            let mut coefficient = SymbolicExprMatrix::zeros(3, 3).unwrap();
            for (i, left) in exp_plus.iter().enumerate().take(n + 1) {
                for (j, middle) in h.iter().enumerate().take(n + 1 - i) {
                    coefficient = coefficient
                        .add(
                            &left
                                .mul(middle)
                                .unwrap()
                                .mul(&exp_minus[n - i - j])
                                .unwrap(),
                        )
                        .unwrap();
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    if n < 3 || i == j {
                        assert_eq!(
                            coefficient.entry(i, j).unwrap(),
                            sw.effective()[n].entry(i, j).unwrap()
                        );
                    }
                }
            }
        }
        assert_ne!(sw.effective()[3].stored_entries(), 0);
    }

    #[test]
    fn zero_cross_block_gap_is_an_error_but_in_block_degeneracy_is_valid() {
        let x = Expr::symbol("shared_energy");
        let energies = [x.clone(), x];
        let v = ints([[0, 1], [1, 1]]);
        let limits = SymbolicMatrixLimits::default();
        assert_eq!(
            schrieffer_wolff(&energies, &v, &[0, 1], limits),
            Err(SchriefferWolffError::ResonantBlocks { row: 0, column: 1 })
        );
        assert_eq!(
            schrieffer_wolff(&energies, &v, &[0], limits),
            Err(SchriefferWolffError::DimensionMismatch)
        );
        let sw = schrieffer_wolff(&energies, &v, &[0, 0], limits).unwrap();
        assert_eq!(sw.effective()[1], v);
        assert!(sw.generators().iter().all(|s| s.stored_entries() == 0));
    }

    #[test]
    fn global_source_and_gap_obligations_survive_zero_perturbation() {
        let delta = Expr::symbol("Delta");
        let restricted = Expr::symbol("restricted");
        let zero = Expr::integer(0);
        let guarded_zero = zero.div(&restricted).unwrap();
        let v = SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, guarded_zero)]).unwrap();
        let sw = schrieffer_wolff(&[delta.clone(), zero], &v, &[1, 0], Default::default()).unwrap();
        assert_eq!(sw.domain_conditions().len(), 2);
        for parameter in [delta, restricted] {
            let reciprocal = parameter.pow_i64(-1).unwrap();
            assert!(
                sw.domain_conditions()
                    .contains(&reciprocal.domain_conditions()[0])
            );
        }
        assert!(
            sw.effective()[1..]
                .iter()
                .all(|coefficient| coefficient.stored_entries() == 0)
        );
    }

    fn ints<const N: usize>(data: [[i64; N]; N]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            data.into_iter()
                .map(|row| row.into_iter().map(Expr::integer).collect())
                .collect(),
        )
        .unwrap()
    }

    fn scaled(matrix: &SymbolicExprMatrix, numerator: i64, denominator: i64) -> SymbolicExprMatrix {
        let q = Expr::rational(numerator, denominator).unwrap();
        SymbolicExprMatrix::from_triplets(
            matrix.rows(),
            matrix.columns(),
            matrix.iter_stored().map(|(i, j, x)| (i, j, x * &q)),
        )
        .unwrap()
    }
}
