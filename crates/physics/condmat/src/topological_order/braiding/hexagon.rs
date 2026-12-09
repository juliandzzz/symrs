//! Exact hexagon residuals in the left-to-right associator convention.

use std::collections::{BTreeMap, btree_map::Entry};

use symrs::Expr;

use super::{BraidedCategory, RSymbolKey, inverse};
use crate::topological_order::error::{Result, TopologicalOrderError};
use crate::topological_order::fusion::{
    FusionCategory, expr_is_zero, expr_simplify, expr_zero_status,
};

/// Which of the two associator/braiding coherence diagrams was checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HexagonKind {
    /// Braiding `a` across the right-hand pair, using `F`.
    First,
    /// Braiding the left-hand pair across `c`, using `F⁻¹`.
    Second,
}

/// Exact coherence certificate for the two hexagons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HexagonReport {
    checked: usize,
    residuals: Vec<HexagonResidual>,
}

impl HexagonReport {
    /// Number of admissible equations visited, including normalized vacuum entries.
    #[must_use]
    pub const fn checked_count(&self) -> usize {
        self.checked
    }

    /// Whether both hexagons hold exactly.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.residuals.is_empty()
    }

    /// Equations whose residual could not be certified zero.
    #[must_use]
    pub fn residuals(&self) -> &[HexagonResidual] {
        &self.residuals
    }
}

/// Exact left side minus right side at one pair of channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HexagonResidual {
    kind: HexagonKind,
    indices: [usize; 6],
    residual: Expr,
}

impl HexagonResidual {
    /// The failing hexagon.
    #[must_use]
    pub const fn kind(&self) -> HexagonKind {
        self.kind
    }

    /// `(a,b,c,d,e,g)` for the first hexagon, `(a,b,c,d,f,g)` for the second.
    #[must_use]
    pub const fn indices(&self) -> [usize; 6] {
        self.indices
    }

    /// The exact non-certified residual.
    #[must_use]
    pub fn residual(&self) -> &Expr {
        &self.residual
    }
}

impl BraidedCategory {
    /// Checks both hexagons over all admissible object and channel tuples.
    pub fn verify_hexagon(&self) -> Result<HexagonReport> {
        let mut report = HexagonReport {
            checked: 0,
            residuals: Vec::new(),
        };
        hexagon_equations(
            self.fusion_category(),
            |RSymbolKey { a, b, c }| self.r_symbol(a, b, c),
            |kind, indices, difference| {
                report.checked += 1;
                let residual = expr_simplify(&difference);
                if !expr_is_zero(&residual) {
                    report.residuals.push(HexagonResidual {
                        kind,
                        indices,
                        residual,
                    });
                }
                Ok(())
            },
        )?;
        Ok(report)
    }
}

pub(super) fn hexagon_equations(
    category: &FusionCategory,
    r_symbol: impl Fn(RSymbolKey) -> Expr,
    mut visit: impl FnMut(HexagonKind, [usize; 6], Expr) -> Result<()>,
) -> Result<()> {
    let ring = category.ring();
    let mut inverses = AssociatorInverses {
        category,
        blocks: BTreeMap::new(),
    };
    for a in 0..ring.rank() {
        for b in 0..ring.rank() {
            for c in 0..ring.rank() {
                for d in 0..ring.rank() {
                    let (left, right) = ring.admissible_f_channels(a, b, c, d);
                    if left.is_empty() {
                        continue;
                    }
                    inverses.ensure([a, b, c, d])?;
                    inverses.ensure([a, c, b, d])?;
                    inverses.ensure([c, a, b, d])?;
                    let (_, cross) = ring.admissible_f_channels(b, a, c, d);
                    let fwd = |a, b, c, e, f| category.f_symbol(a, b, c, d, e, f);
                    let inv = |a, b, c, f, e| inverses.coefficient([a, b, c, d], f, e);
                    let r = |a, b, c| r_symbol(RSymbolKey::new(a, b, c));
                    for &g in &cross {
                        for &e in &left {
                            let first = r(a, b, e) * fwd(b, a, c, e, g) * r(a, c, g)
                                - Expr::add(right.iter().map(|&f| {
                                    fwd(a, b, c, e, f) * r(a, f, d) * fwd(b, c, a, f, g)
                                }));
                            visit(HexagonKind::First, [a, b, c, d, e, g], first)?;
                        }
                        for &f in &right {
                            let second = r(b, c, f) * inv(a, c, b, f, g) * r(a, c, g)
                                - Expr::add(left.iter().map(|&e| {
                                    inv(a, b, c, f, e) * r(e, c, d) * inv(c, a, b, e, g)
                                }));
                            visit(HexagonKind::Second, [a, b, c, d, f, g], second)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

struct AssociatorInverses<'a> {
    category: &'a FusionCategory,
    blocks: BTreeMap<[usize; 4], InverseBlock>,
}

impl AssociatorInverses<'_> {
    fn ensure(&mut self, key @ [a, b, c, d]: [usize; 4]) -> Result<()> {
        if let Entry::Vacant(entry) = self.blocks.entry(key) {
            let f = self.category.f_matrix(a, b, c, d)?;
            entry.insert(InverseBlock {
                left: f.left_channels().to_vec(),
                right: f.right_channels().to_vec(),
                entries: invert_block(f.entries()).ok_or_else(|| {
                    TopologicalOrderError::InvalidFSymbol {
                        detail: format!("could not certify associator block {key:?} invertible"),
                    }
                })?,
            });
        }
        Ok(())
    }

    fn coefficient(&self, key: [usize; 4], f: usize, e: usize) -> Expr {
        let block = &self.blocks[&key];
        let row = block
            .right
            .binary_search(&f)
            .expect("admissible right channel");
        let col = block
            .left
            .binary_search(&e)
            .expect("admissible left channel");
        block.entries[row][col].clone()
    }
}

struct InverseBlock {
    left: Vec<usize>,
    right: Vec<usize>,
    entries: Vec<Vec<Expr>>,
}

fn invert_block(matrix: &[Vec<Expr>]) -> Option<Vec<Vec<Expr>>> {
    let size = matrix.len();
    let mut augmented: Vec<_> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .cloned()
                .chain((0..size).map(|j| Expr::integer(u8::from(i == j))))
                .collect::<Vec<_>>()
        })
        .collect();
    for col in 0..size {
        let pivot = (col..size).find_map(|r| {
            (expr_zero_status(&augmented[r][col]) == Some(false))
                .then(|| inverse(&augmented[r][col]).ok().map(|value| (r, value)))
                .flatten()
        })?;
        augmented.swap(col, pivot.0);
        let (upper, tail) = augmented.split_at_mut(col);
        let (row, lower) = tail.split_first_mut().expect("pivot row in range");
        row[col] = Expr::integer(1);
        for value in &mut row[col + 1..] {
            *value = expr_simplify(&(&*value * &pivot.1));
        }
        for other in upper.iter_mut().chain(lower) {
            let factor = std::mem::replace(&mut other[col], Expr::integer(0));
            if expr_is_zero(&factor) {
                continue;
            }
            for (value, pivot_value) in other[col + 1..].iter_mut().zip(&row[col + 1..]) {
                *value = expr_simplify(&(&*value - &factor * pivot_value));
            }
        }
    }
    Some(
        augmented
            .into_iter()
            .map(|row| row.into_iter().skip(size).collect())
            .collect(),
    )
}
