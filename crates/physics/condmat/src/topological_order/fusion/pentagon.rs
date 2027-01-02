//! Exact coherence and orthogonality certificates for associator blocks.

use symrs_algebra::linear::exact_field;
use symrs_core::Expr;

use super::field::{ExprField, entry_nodes};
use super::{
    FSymbolKey, FusionCategory, FusionRing, expr_conj, expr_is_zero, expr_simplify, external_blocks,
};
use crate::topological_order::error::{Result, TopologicalOrderError};

/// Result of checking all admissible pentagon equations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PentagonReport {
    checked: usize,
    residuals: Vec<PentagonResidual>,
}

impl PentagonReport {
    /// Number of exact equations checked.
    pub const fn checked_count(&self) -> usize {
        self.checked
    }

    /// Whether all residuals were certified zero.
    pub fn is_valid(&self) -> bool {
        self.residuals.is_empty()
    }

    /// Equations whose residual could not be certified zero.
    pub fn residuals(&self) -> &[PentagonResidual] {
        &self.residuals
    }
}

/// Residual of a single pentagon equation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PentagonResidual {
    indices: [usize; 9],
    residual: Expr,
}

impl PentagonResidual {
    /// External objects and channels in order `(a,b,c,d,e,f,g,h,k)`.
    pub const fn indices(&self) -> [usize; 9] {
        self.indices
    }

    /// Exact left side minus right side.
    pub fn residual(&self) -> &Expr {
        &self.residual
    }
}

/// Result of checking the Gram matrix `F†F` in every associator block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitarityReport {
    blocks_checked: usize,
    residuals: Vec<UnitarityResidual>,
}

impl UnitarityReport {
    /// Number of nonempty blocks checked.
    pub const fn blocks_checked(&self) -> usize {
        self.blocks_checked
    }

    /// Whether the associator is certified unitary.
    pub fn is_valid(&self) -> bool {
        self.residuals.is_empty()
    }

    /// Gram-matrix entries not certified to equal the identity.
    pub fn residuals(&self) -> &[UnitarityResidual] {
        &self.residuals
    }
}

/// Residual of one Gram-matrix coefficient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitarityResidual {
    block: [usize; 4],
    columns: [usize; 2],
    residual: Expr,
}

impl UnitarityResidual {
    /// External objects `(a,b,c,d)` identifying `F_d^{abc}`.
    pub const fn block(&self) -> [usize; 4] {
        self.block
    }

    /// The two right-bracketing channel labels, not matrix offsets.
    pub const fn columns(&self) -> [usize; 2] {
        self.columns
    }

    /// Exact Gram coefficient minus the corresponding identity coefficient.
    pub fn residual(&self) -> &Expr {
        &self.residual
    }
}

impl FusionCategory {
    /// Checks every admissible pair of external basis trees in the pentagon.
    pub fn verify_pentagon(&self) -> Result<PentagonReport> {
        for entry in self.f_symbols.values() {
            entry_nodes(entry)?;
        }
        let mut report = PentagonReport {
            checked: 0,
            residuals: Vec::new(),
        };
        for constraint in pentagon_constraints(self.ring()) {
            report.checked += 1;
            let lhs = Expr::mul(constraint.left().map(|key| self.coefficient(key)));
            let rhs = Expr::add(
                constraint
                    .right()
                    .map(|term| Expr::mul(term.map(|key| self.coefficient(key)))),
            );
            let residual = lhs - rhs;
            if !expr_is_zero(&residual) {
                let residual = expr_simplify(&residual);
                entry_nodes(&residual)?;
                report.residuals.push(PentagonResidual {
                    indices: constraint.indices,
                    residual,
                });
            }
        }
        Ok(report)
    }

    /// Checks `F†F = I` in every associator block.
    pub fn verify_unitarity(&self) -> Result<UnitarityReport> {
        let mut report = UnitarityReport {
            blocks_checked: 0,
            residuals: Vec::new(),
        };
        for block in external_blocks(self.ring().rank()) {
            let matrix = self.block(block);
            if matrix.right.is_empty() {
                continue;
            }
            report.blocks_checked += 1;
            let conjugated: Vec<Vec<_>> = matrix
                .entries
                .iter()
                .map(|row| row.iter().map(expr_conj).collect())
                .collect();
            for (i, &f) in matrix.right.iter().enumerate() {
                for (j, &g) in matrix.right.iter().enumerate() {
                    let gram = Expr::add(
                        conjugated
                            .iter()
                            .zip(&matrix.entries)
                            .map(|(conj, row)| &conj[i] * &row[j]),
                    );
                    let residual = gram - Expr::integer(usize::from(i == j));
                    if !expr_is_zero(&residual) {
                        report.residuals.push(UnitarityResidual {
                            block,
                            columns: [f, g],
                            residual: expr_simplify(&residual),
                        });
                    }
                }
            }
        }
        Ok(report)
    }

    pub(super) fn verify_invertibility(&self) -> Result<()> {
        for block in external_blocks(self.ring().rank()) {
            if !has_full_rank(self.block(block).entries)? {
                return Err(TopologicalOrderError::InvalidFSymbol {
                    detail: format!("singular associator block {block:?}"),
                });
            }
        }
        Ok(())
    }
}

fn has_full_rank(rows: Vec<Vec<Expr>>) -> Result<bool> {
    let (field, matrix) = ExprField::associator(&rows)?;
    Ok(exact_field::rank_with(&field, &matrix)? == matrix.rows())
}

pub(super) struct PentagonConstraint<'a> {
    ring: &'a FusionRing,
    indices: [usize; 9],
}

impl PentagonConstraint<'_> {
    pub(super) fn left(&self) -> [FSymbolKey; 2] {
        let [a, b, c, d, e, f, g, h, k] = self.indices;
        [
            FSymbolKey {
                a: f,
                b: c,
                c: d,
                d: e,
                e: g,
                f: h,
            },
            FSymbolKey {
                a,
                b,
                c: h,
                d: e,
                e: f,
                f: k,
            },
        ]
    }

    pub(super) fn right(&self) -> impl Iterator<Item = [FSymbolKey; 3]> + '_ {
        let [a, b, c, d, e, f, g, h, k] = self.indices;
        self.ring
            .outputs(b, c)
            .filter(move |&l| self.ring.n(a, l, g) != 0 && self.ring.n(l, d, k) != 0)
            .map(move |l| {
                [
                    FSymbolKey {
                        a,
                        b,
                        c,
                        d: g,
                        e: f,
                        f: l,
                    },
                    FSymbolKey {
                        a,
                        b: l,
                        c: d,
                        d: e,
                        e: g,
                        f: k,
                    },
                    FSymbolKey {
                        a: b,
                        b: c,
                        c: d,
                        d: k,
                        e: l,
                        f: h,
                    },
                ]
            })
    }
}

pub(super) fn pentagon_constraints(
    ring: &FusionRing,
) -> impl Iterator<Item = PentagonConstraint<'_>> + '_ {
    external_blocks(ring.rank()).flat_map(move |[a, b, c, d]| {
        // Couple initial and final trees by their total output. The intermediate f⊗h edge
        // can be absent, in which case the corresponding left-hand product is zero.
        ring.outputs(a, b).flat_map(move |f| {
            ring.outputs(f, c).flat_map(move |g| {
                ring.outputs(g, d).flat_map(move |e| {
                    ring.outputs(c, d).flat_map(move |h| {
                        ring.outputs(b, h)
                            .filter(move |&k| ring.n(a, k, e) != 0)
                            .map(move |k| PentagonConstraint {
                                ring,
                                indices: [a, b, c, d, e, f, g, h, k],
                            })
                    })
                })
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::super::field::{MAX_ENTRY_NODES, MAX_RANK_WORK};
    use super::*;
    use symrs_core::DomainCondition;

    #[test]
    fn rank_certification_pivots_exactly_and_respects_guards() {
        let matrix = |rows: [[i32; 2]; 2]| rows.map(|row| row.map(Expr::integer).to_vec()).to_vec();
        assert_eq!(has_full_rank(matrix([[0, 3], [2, 1]])), Ok(true));
        assert_eq!(has_full_rank(matrix([[2, 3], [4, 6]])), Ok(false));
        assert_eq!(has_full_rank(matrix([[2, 3], [1, 2]])), Ok(true));
        let guarded =
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(Expr::symbol("x")));
        let mut triangular = matrix([[1, 0], [1, 1]]);
        triangular[1][0] = guarded.clone();
        assert_eq!(
            has_full_rank(triangular),
            Err(TopologicalOrderError::InconclusivePivot)
        );
        assert_eq!(
            has_full_rank(vec![vec![guarded]]),
            Err(TopologicalOrderError::InconclusivePivot)
        );
    }

    #[test]
    fn rank_exhaustion_is_not_a_singularity_verdict() {
        let dag = (0..40).fold(Expr::symbol("x"), |x, _| Expr::apply("f", [x.clone(), x]));
        assert!(matches!(
            has_full_rank(vec![vec![dag]]),
            Err(TopologicalOrderError::LimitExceeded {
                limit: MAX_ENTRY_NODES,
                ..
            })
        ));
        let wide = Expr::apply("f", vec![Expr::integer(1); 64]);
        let large = vec![vec![wide; 32]; 32];
        assert!(matches!(
            has_full_rank(large),
            Err(TopologicalOrderError::LimitExceeded {
                limit: MAX_RANK_WORK,
                ..
            })
        ));
    }
}
