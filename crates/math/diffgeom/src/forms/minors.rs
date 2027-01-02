//! Sparse exterior powers of the inverse metric and Jacobian.

use std::collections::{BTreeMap, BTreeSet};

use crate::metric::determinant;
use symrs::math::linear::exact_field::{ExactFieldRref, FieldError, rref};
use symrs::math::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs::math::linear::{DenseMatrix, FieldContext};
use symrs::math::simplify::{BridgeOptions, ExprFieldBridge};
use symrs::math::{RationalFunctionMatrix, RationalFunctionMatrixError};
use symrs::{Expr, RationalFunction};

use super::{ordered_blade, signed, wedge_blades};
use crate::GeometryError;
use crate::scalar::{bridge_error, is_zero, negate, normalize};

type Row<'a> = BTreeMap<usize, &'a Expr>;
type Minors = BTreeMap<Vec<usize>, Expr>;

pub(super) struct ExteriorMap<'a> {
    rows: Vec<Row<'a>>,
}

impl<'a> ExteriorMap<'a> {
    pub(super) fn new(
        height: usize,
        entries: impl Iterator<Item = (usize, usize, &'a Expr)>,
    ) -> Self {
        let mut rows = vec![Row::new(); height];
        for (i, j, entry) in entries {
            if !is_zero(entry) {
                rows[i].insert(j, entry);
            }
        }
        Self { rows }
    }

    pub(super) fn from_rows(rows: &'a [Vec<Expr>]) -> Self {
        Self::new(
            rows.len(),
            rows.iter()
                .enumerate()
                .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, value)| (i, j, value))),
        )
    }

    pub(super) fn maximal_minor(&self) -> Result<Option<Expr>, GeometryError> {
        // A formal pivot may vanish after restoring opaque atoms (e.g. sin² +
        // cos² − 1). Select columns over normalized chart scalars, then take
        // the determinant of the original columns, not of guarded quotients.
        let mut columns = BTreeMap::<usize, BTreeMap<usize, Expr>>::new();
        for (i, row) in self.rows.iter().enumerate() {
            symrs::check_cancelled()?;
            for (&j, &entry) in row {
                columns.entry(j).or_default().insert(i, entry.clone());
            }
        }
        let mut span = OnlineBasis::rank_only(ChartField, PivotDirection::Ascending);
        let mut selected = Vec::new();
        for (j, column) in columns {
            if span.insert(column).map_err(rank_error)?.is_some() {
                selected.push(j);
                if selected.len() == self.rows.len() {
                    break;
                }
            }
        }
        if selected.len() != self.rows.len() {
            return Ok(None);
        }
        let square = self
            .rows
            .iter()
            .map(|row| {
                selected
                    .iter()
                    .map(|j| {
                        row.get(j)
                            .copied()
                            .cloned()
                            .unwrap_or_else(|| Expr::integer(0))
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        Ok(Some(determinant(&square)?))
    }

    pub(super) fn blade(&self, axes: &[usize]) -> Result<Minors, GeometryError> {
        symrs::check_cancelled()?;
        let rows: Vec<_> = axes.iter().map(|&i| &self.rows[i]).collect();
        if rows.iter().any(|row| row.is_empty()) {
            return Ok(Minors::new());
        }
        if let [row] = rows.as_slice() {
            return Ok(row
                .iter()
                .map(|(&axis, &value)| (vec![axis], value.clone()))
                .collect());
        }
        if rows.iter().all(|row| row.len() == 1) {
            let columns: Vec<_> = rows.iter().flat_map(|row| row.keys().copied()).collect();
            let Some((basis, odd)) = ordered_blade(&columns) else {
                return Ok(Minors::new());
            };
            let value = Expr::mul(rows.iter().flat_map(|row| row.values().copied().cloned()));
            return Ok(BTreeMap::from([(basis, signed(value, odd))]));
        }
        match Echelon::new(&rows)? {
            Some(reduced) => reduced.minors(),
            None => Ok(Minors::new()),
        }
    }
}

// In RREF each partial blade extends uniquely by the remaining pivot columns.
// Thus intermediate support cannot exceed final support, even near top degree.
struct Echelon {
    columns: Vec<usize>,
    reduced: ExactFieldRref<RationalFunction>,
    determinant: RationalFunction,
    bridge: ExprFieldBridge,
}

impl Echelon {
    fn new(rows: &[&Row<'_>]) -> Result<Option<Self>, GeometryError> {
        let columns: BTreeSet<_> = rows.iter().flat_map(|row| row.keys().copied()).collect();
        let k = rows.len();
        if columns.len() < k {
            return Ok(None);
        }
        let columns: Vec<_> = columns.into_iter().collect();
        let mut bridge = ExprFieldBridge::new(BridgeOptions {
            preserve_conditions: false,
            ..Default::default()
        });
        let zero = Expr::integer(0);
        let mut values = Vec::new();
        values.try_reserve_exact(
            k.checked_mul(columns.len())
                .ok_or(GeometryError::SizeOverflow)?,
        )?;
        for row in rows {
            symrs::check_cancelled()?;
            values.extend(
                columns
                    .iter()
                    .map(|axis| row.get(axis).copied().unwrap_or(&zero)),
            );
        }
        let entries = bridge.intern_many(values).map_err(bridge_error)?;
        let matrix =
            DenseMatrix::new(k, columns.len(), entries).map_err(|_| GeometryError::SizeOverflow)?;
        let reduced = rref(&matrix).map_err(RationalFunctionMatrixError::from)?;
        if reduced.pivots.len() != k {
            return Ok(None);
        }
        let mut square = Vec::new();
        for i in 0..k {
            square.extend(reduced.pivots.iter().map(|&j| matrix[(i, j)].clone()));
        }
        let determinant = RationalFunctionMatrix::new(k, k, square)?.determinant()?;
        Ok(Some(Self {
            columns,
            reduced,
            determinant,
            bridge,
        }))
    }

    fn restore(&self, value: &RationalFunction) -> Result<Expr, GeometryError> {
        normalize(self.bridge.restore(value).map_err(bridge_error)?)
    }

    fn minors(&self) -> Result<Minors, GeometryError> {
        // Scale by the pivot minor before restoring any expressions. The RREF
        // denominators cancel in the field and impose no new domain guards.
        let mut blades = BTreeMap::from([(Vec::new(), self.determinant.clone())]);
        for i in 0..self.reduced.matrix.rows() {
            let mut next = BTreeMap::new();
            for (j, &axis) in self.columns.iter().enumerate() {
                let value = &self.reduced.matrix[(i, j)];
                if value.is_zero() {
                    continue;
                }
                for (basis, coefficient) in &blades {
                    symrs::check_cancelled()?;
                    let Some((product, odd)) = wedge_blades(basis, &[axis]) else {
                        continue;
                    };
                    let term = coefficient.mul(value)?;
                    let entry = next.entry(product).or_insert_with(RationalFunction::zero);
                    *entry = if odd {
                        entry.sub(&term)?
                    } else {
                        entry.add(&term)?
                    };
                }
            }
            next.retain(|_, value| !value.is_zero());
            blades = next;
        }
        blades
            .into_iter()
            .map(|(basis, value)| Ok((basis, self.restore(&value)?)))
            .collect()
    }
}

struct ChartField;

impl FieldContext<Expr> for ChartField {
    type Error = GeometryError;

    fn zero(&self) -> Expr {
        Expr::integer(0)
    }
    fn one(&self) -> Expr {
        Expr::integer(1)
    }
    fn is_zero(&self, x: &Expr) -> bool {
        is_zero(x)
    }
    fn try_is_zero(&self, x: &Expr) -> Result<bool, Self::Error> {
        Ok(is_zero(&normalize(x.clone())?))
    }
    fn sub(&self, x: &Expr, y: &Expr) -> Result<Expr, Self::Error> {
        normalize(x - y)
    }
    fn mul(&self, x: &Expr, y: &Expr) -> Result<Expr, Self::Error> {
        normalize(x * y)
    }
    fn neg(&self, x: &Expr) -> Expr {
        negate(x.clone())
    }
    fn try_inv(&self, x: &Expr) -> Option<Expr> {
        Expr::pow(x.clone(), -1).ok()
    }
    fn try_inverse(&self, x: &Expr) -> Result<Option<Expr>, Self::Error> {
        Ok(Some(Expr::pow(x.clone(), -1)?))
    }
}

fn rank_error(error: FieldError<GeometryError>) -> GeometryError {
    match error {
        FieldError::Cancelled(e) => e.into(),
        FieldError::Arithmetic(e) => e,
        FieldError::Shape(_) => GeometryError::SizeOverflow,
        FieldError::NonUnit => unreachable!("nonzero chart scalar on its regular locus"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_profile_skips_identically_zero_chart_minors() {
        let t = Expr::symbol("t");
        let s = Expr::apply("sin", [t.clone()]);
        let c = Expr::apply("cos", [t]);
        let mut rows = vec![
            vec![s.clone(), c.clone()],
            vec![Expr::integer(1) - &c * &c, &s * &c],
        ];
        assert_eq!(ExteriorMap::from_rows(&rows).maximal_minor().unwrap(), None);
        rows[0].push(Expr::integer(0));
        rows[1].push(Expr::integer(1));
        assert_eq!(
            ExteriorMap::from_rows(&rows).maximal_minor().unwrap(),
            Some(s)
        );
    }
}
