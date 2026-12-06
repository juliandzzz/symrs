use symrs_algebra::modular::finite_field::PrimeField;

use crate::boolean_gb::{FqPolynomial, GroebnerError, GroebnerLimits, WorkBudget};
use crate::zk::fiber::FieldFiber;

use super::layout::{Cell, Geometry, Layout};
use super::lookup::StaticTable;
use super::{ActiveRows, TableAuditError, TableCell, TablePolynomial, WitnessMultiplicity};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct TableModel {
    layout: Layout,
    gates: Vec<(ActiveRows, TablePolynomial)>,
    copies: Vec<(TableCell, TableCell)>,
    lookups: Vec<Lookup>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Lookup {
    rows: ActiveRows,
    query: Vec<TablePolynomial>,
    table: StaticTable,
}

impl TableModel {
    pub(super) fn new(
        field: PrimeField,
        rows: usize,
        private_columns: usize,
        fixed: Vec<Vec<u64>>,
        public_columns: usize,
        geometry: Geometry,
    ) -> Result<Self, TableAuditError> {
        Ok(Self {
            layout: Layout::new(
                field,
                rows,
                private_columns,
                fixed,
                public_columns,
                geometry,
            )?,
            gates: Vec::new(),
            copies: Vec::new(),
            lookups: Vec::new(),
        })
    }

    pub(super) fn add_gate(
        &mut self,
        rows: ActiveRows,
        polynomial: TablePolynomial,
    ) -> Result<(), TableAuditError> {
        let rows = self.layout.active_rows(rows)?;
        self.layout.check_polynomial(&polynomial, false)?;
        self.gates.push((rows, polynomial));
        Ok(())
    }

    pub(super) fn add_transition(
        &mut self,
        polynomial: TablePolynomial,
    ) -> Result<(), TableAuditError> {
        self.layout.check_polynomial(&polynomial, true)?;
        let rows = ActiveRows::Range(0..self.layout.rows() - 1);
        self.gates.push((rows, polynomial));
        Ok(())
    }

    pub(super) fn add_copy(
        &mut self,
        left: TableCell,
        right: TableCell,
    ) -> Result<(), TableAuditError> {
        self.layout.check_cell(left)?;
        self.layout.check_cell(right)?;
        self.copies.push((left, right));
        Ok(())
    }

    pub(super) fn add_lookup(
        &mut self,
        rows: ActiveRows,
        query: Vec<TablePolynomial>,
        tuples: Vec<Vec<u64>>,
    ) -> Result<(), TableAuditError> {
        let rows = self.layout.active_rows(rows)?;
        for polynomial in &query {
            self.layout.check_polynomial(polynomial, false)?;
        }
        let table = StaticTable::new(self.layout.field(), query.len(), tuples)?;
        self.lookups.push(Lookup { rows, query, table });
        Ok(())
    }

    pub(super) fn is_satisfied(
        &self,
        public: &[u64],
        private: &[u64],
    ) -> Result<bool, TableAuditError> {
        self.validate_assignments(public, private)?;
        Ok(self.satisfies(public, private, |_| Ok(()))?)
    }

    pub(super) fn validate_assignments(
        &self,
        public: &[u64],
        private: &[u64],
    ) -> Result<(PrimeField, usize), TableAuditError> {
        self.layout.check_public(public.len())?;
        if private.len() != self.layout.private_len() {
            return Err(TableAuditError::PrivateLength {
                expected: self.layout.private_len(),
                actual: private.len(),
            });
        }
        Ok((self.layout.field(), self.layout.rows()))
    }

    pub(super) fn active_constraints(
        &self,
    ) -> impl Iterator<Item = (Vec<usize>, &TablePolynomial)> {
        self.gates
            .iter()
            .map(|(rows, constraint)| (rows.iter(self.layout.rows()).collect(), constraint))
    }

    pub(super) fn classify(
        &self,
        public: &[u64],
        limits: GroebnerLimits,
    ) -> Result<WitnessMultiplicity, TableAuditError> {
        self.layout.check_public(public.len())?;
        let ring = FieldFiber::new(self.layout.field(), self.layout.private_len())?;
        let mut work = WorkBudget::new(limits);
        let generators = self.equations(&ring, public, &mut work)?;
        Ok(ring.classify(generators, &mut work, |point, work| {
            work.charge(point.len())?;
            assert!(
                self.satisfies(public, point, |cost| work.charge(cost))?,
                "basis point failed the original table constraints",
            );
            Ok(point.to_vec())
        })?)
    }

    fn satisfies(
        &self,
        public: &[u64],
        private: &[u64],
        mut charge: impl FnMut(usize) -> Result<(), GroebnerError>,
    ) -> Result<bool, GroebnerError> {
        let rows = self.layout.rows();
        let field = self.layout.field();
        let value = |cell| match cell {
            Cell::Private(index) => field.normalize(private[index]),
            Cell::Public(index) => field.normalize(public[index]),
            Cell::Fixed(value) => value,
        };
        let evaluate = |polynomial: &TablePolynomial, row, charge: &mut _| {
            evaluate_polynomial(
                field,
                polynomial,
                |query| value(self.layout.resolve(query, row)),
                charge,
            )
        };
        for (active, polynomial) in &self.gates {
            charge(1)?;
            for row in active.iter(rows) {
                if evaluate(polynomial, row, &mut charge)? != 0 {
                    return Ok(false);
                }
            }
        }
        for &(left, right) in &self.copies {
            charge(1)?;
            if value(self.layout.cell(left)) != value(self.layout.cell(right)) {
                return Ok(false);
            }
        }
        for lookup in &self.lookups {
            charge(1)?;
            for row in lookup.rows.iter(rows) {
                charge(lookup.query.len())?;
                let tuple = lookup
                    .query
                    .iter()
                    .map(|p| evaluate(p, row, &mut charge))
                    .collect::<Result<Vec<_>, _>>()?;
                if !lookup.table.contains(&tuple, &mut charge)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn equations(
        &self,
        ring: &FieldFiber,
        public: &[u64],
        work: &mut WorkBudget,
    ) -> Result<Vec<FqPolynomial>, GroebnerError> {
        let rows = self.layout.rows();
        let lowering = Lowering {
            layout: &self.layout,
            ring,
            public,
        };
        let mut generators = Vec::new();
        for (active, polynomial) in &self.gates {
            work.charge(1)?;
            for row in active.iter(rows) {
                generators.push(lowering.polynomial(polynomial, row, work)?);
            }
        }
        for &(left, right) in &self.copies {
            work.charge(2)?;
            generators.push(lowering.copy(left, right));
        }
        for lookup in &self.lookups {
            work.charge(1)?;
            for row in lookup.rows.iter(rows) {
                work.charge(lookup.query.len())?;
                let query = lookup
                    .query
                    .iter()
                    .map(|p| lowering.polynomial(p, row, work))
                    .collect::<Result<Vec<_>, _>>()?;
                lookup
                    .table
                    .equations(ring, &query, &mut generators, work)?;
            }
        }
        Ok(generators)
    }
}

fn evaluate_polynomial(
    field: PrimeField,
    polynomial: &TablePolynomial,
    evaluate_query: impl Fn(super::TableQuery) -> u64,
    charge: &mut impl FnMut(usize) -> Result<(), GroebnerError>,
) -> Result<u64, GroebnerError> {
    charge(1)?;
    charge(polynomial.terms.len())?;
    let mut sum = 0;
    for (coefficient, monomial) in &polynomial.terms {
        charge(monomial.len())?;
        let value = monomial
            .iter()
            .fold(*coefficient, |value, &(query, exponent)| {
                field.multiply(value, field.pow(evaluate_query(query), exponent))
            });
        sum = field.add(sum, value);
    }
    Ok(sum)
}

struct Lowering<'a> {
    layout: &'a Layout,
    ring: &'a FieldFiber,
    public: &'a [u64],
}

impl Lowering<'_> {
    fn polynomial(
        &self,
        polynomial: &TablePolynomial,
        row: usize,
        work: &mut WorkBudget,
    ) -> Result<FqPolynomial, GroebnerError> {
        work.charge(1)?;
        work.charge(polynomial.terms.len())?;
        let terms = polynomial
            .terms
            .iter()
            .map(|(coefficient, monomial)| {
                work.charge(monomial.len())?;
                let factors = monomial
                    .iter()
                    .map(|&(query, power)| (self.layout.resolve(query, row), power));
                Ok(self.term(*coefficient, factors))
            })
            .collect::<Result<Vec<_>, GroebnerError>>()?;
        Ok(self.ring.polynomial(terms))
    }

    fn copy(&self, left: TableCell, right: TableCell) -> FqPolynomial {
        self.ring.polynomial([
            self.term(1, [(self.layout.cell(left), 1)]),
            self.term(
                self.layout.field().negate(1),
                [(self.layout.cell(right), 1)],
            ),
        ])
    }

    fn term(
        &self,
        mut coefficient: u64,
        factors: impl IntoIterator<Item = (Cell, u64)>,
    ) -> (Vec<u64>, u64) {
        let field = self.layout.field();
        let mut powers = self.ring.exponents();
        for (cell, exponent) in factors {
            match cell {
                Cell::Private(index) => {
                    powers[index] = self.ring.function_power(powers[index], exponent)
                }
                Cell::Public(index) => {
                    coefficient =
                        field.multiply(coefficient, field.pow(self.public[index], exponent))
                }
                Cell::Fixed(value) => {
                    coefficient = field.multiply(coefficient, field.pow(value, exponent))
                }
            }
        }
        (powers, coefficient)
    }
}
