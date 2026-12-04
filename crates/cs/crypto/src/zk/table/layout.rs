use symrs_algebra::modular::finite_field::PrimeField;

use super::{ActiveRows, TableAuditError, TableCell, TableColumn, TablePolynomial, TableQuery};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Geometry {
    Plonkish,
    Air,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Layout {
    field: PrimeField,
    geometry: Geometry,
    rows: usize,
    private_columns: usize,
    public_columns: usize,
    fixed: Vec<Vec<u64>>,
}

#[derive(Clone, Copy)]
pub(super) enum Cell {
    Private(usize),
    Public(usize),
    Fixed(u64),
}

impl Layout {
    pub(super) fn new(
        field: PrimeField,
        rows: usize,
        private_columns: usize,
        mut fixed: Vec<Vec<u64>>,
        public_columns: usize,
        geometry: Geometry,
    ) -> Result<Self, TableAuditError> {
        if rows == 0 {
            return Err(TableAuditError::EmptyTable);
        }
        if rows.checked_mul(private_columns).is_none()
            || (geometry == Geometry::Plonkish && rows.checked_mul(public_columns).is_none())
        {
            return Err(TableAuditError::LayoutOverflow);
        }
        for (column, values) in fixed.iter_mut().enumerate() {
            if values.len() != rows {
                return Err(TableAuditError::FixedColumnLength {
                    column,
                    expected: rows,
                    actual: values.len(),
                });
            }
            for value in values {
                *value = field.normalize(*value);
            }
        }
        Ok(Self {
            field,
            geometry,
            rows,
            private_columns,
            public_columns,
            fixed,
        })
    }

    pub(super) const fn field(&self) -> PrimeField {
        self.field
    }

    pub(super) const fn rows(&self) -> usize {
        self.rows
    }

    pub(super) const fn private_len(&self) -> usize {
        self.rows * self.private_columns
    }

    pub(super) fn check_public(&self, actual: usize) -> Result<(), TableAuditError> {
        let expected = match self.geometry {
            Geometry::Plonkish => self.rows * self.public_columns,
            Geometry::Air => self.public_columns,
        };
        if actual != expected {
            return Err(TableAuditError::PublicLength { expected, actual });
        }
        Ok(())
    }

    pub(super) fn active_rows(
        &self,
        mut active: ActiveRows,
    ) -> Result<ActiveRows, TableAuditError> {
        match &mut active {
            ActiveRows::All => {}
            ActiveRows::Range(range) => {
                if range.start > range.end || range.end > self.rows {
                    return Err(TableAuditError::InvalidRowRange {
                        start: range.start,
                        end: range.end,
                        rows: self.rows,
                    });
                }
            }
            ActiveRows::Explicit(rows) => {
                for &row in rows.iter() {
                    self.check_row(row)?;
                }
                rows.sort_unstable();
                rows.dedup();
            }
        }
        Ok(active)
    }

    pub(super) fn check_polynomial(
        &self,
        polynomial: &TablePolynomial,
        transition: bool,
    ) -> Result<(), TableAuditError> {
        for (_, monomial) in &polynomial.terms {
            for &(TableQuery { column, rotation }, _) in monomial {
                self.check_column(column)?;
                let next_row = transition && matches!(column, TableColumn::Advice(_));
                if self.geometry == Geometry::Air && !(0..=i32::from(next_row)).contains(&rotation)
                {
                    return Err(TableAuditError::AirRotation { column, rotation });
                }
            }
        }
        Ok(())
    }

    pub(super) fn check_cell(&self, cell: TableCell) -> Result<(), TableAuditError> {
        self.check_row(cell.row)?;
        self.check_column(cell.column)
    }

    pub(super) fn resolve(&self, query: TableQuery, row: usize) -> Cell {
        let rotated = match self.geometry {
            Geometry::Plonkish => {
                (row as i128 + i128::from(query.rotation)).rem_euclid(self.rows as i128) as usize
            }
            Geometry::Air => row + query.rotation as usize,
        };
        self.cell(TableCell::new(query.column, rotated))
    }

    pub(super) fn cell(&self, cell: TableCell) -> Cell {
        let TableCell { column, row } = cell;
        match column {
            TableColumn::Advice(i) => Cell::Private(i * self.rows + row),
            TableColumn::Instance(i) => Cell::Public(match self.geometry {
                Geometry::Plonkish => i * self.rows + row,
                Geometry::Air => i,
            }),
            TableColumn::Fixed(i) => Cell::Fixed(self.fixed[i][row]),
        }
    }

    fn check_column(&self, column: TableColumn) -> Result<(), TableAuditError> {
        let (index, count) = match column {
            TableColumn::Advice(index) => (index, self.private_columns),
            TableColumn::Fixed(index) => (index, self.fixed.len()),
            TableColumn::Instance(index) => (index, self.public_columns),
        };
        if index >= count {
            return Err(TableAuditError::ColumnOutOfRange { column });
        }
        Ok(())
    }

    fn check_row(&self, row: usize) -> Result<(), TableAuditError> {
        if row >= self.rows {
            return Err(TableAuditError::RowOutOfRange {
                row,
                rows: self.rows,
            });
        }
        Ok(())
    }
}

impl ActiveRows {
    pub(super) fn iter(&self, rows: usize) -> impl Iterator<Item = usize> + '_ {
        let (range, explicit): (_, &[usize]) = match self {
            Self::All => (0..rows, &[]),
            Self::Range(range) => (range.clone(), &[]),
            Self::Explicit(indices) => (0..0, indices),
        };
        range.chain(explicit.iter().copied())
    }
}
