//! Exact coherence and orthogonality certificates for associator blocks.

use symrs::Expr;

use super::exact_expr::expr_zero_status;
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
                report.residuals.push(PentagonResidual {
                    indices: constraint.indices,
                    residual: expr_simplify(&residual),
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
            if !has_full_rank(self.block(block).entries) {
                return Err(TopologicalOrderError::InvalidFSymbol {
                    detail: format!("could not certify associator block {block:?} invertible"),
                });
            }
        }
        Ok(())
    }
}

fn has_full_rank(mut rows: Vec<Vec<Expr>>) -> bool {
    for col in 0..rows.len() {
        let Some(pivot) =
            (col..rows.len()).find(|&r| expr_zero_status(&rows[r][col]) == Some(false))
        else {
            return false;
        };
        rows.swap(col, pivot);
        if col + 1 == rows.len() {
            continue;
        }
        let (upper, lower) = rows.split_at_mut(col + 1);
        let pivot_row = &upper[col];
        let inverse = Expr::pow(pivot_row[col].clone(), -1)
            .expect("certified nonzero pivot")
            .without_conditions();
        for row in lower {
            if expr_is_zero(&row[col]) {
                continue;
            }
            let scale = &row[col] * &inverse;
            for j in col + 1..row.len() {
                row[j] = expr_simplify(&(&row[j] - &scale * &pivot_row[j]));
            }
        }
    }
    true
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
