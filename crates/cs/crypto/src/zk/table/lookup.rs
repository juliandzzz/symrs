use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::modular::finite_field::PrimeField;

use crate::boolean_gb::{FqPolynomial, GroebnerError, WorkBudget};

use super::TableAuditError;
use crate::zk::fiber::FieldFiber;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct StaticTable {
    tuples: Vec<Vec<u64>>,
}

impl StaticTable {
    pub(super) fn new(
        field: PrimeField,
        arity: usize,
        mut tuples: Vec<Vec<u64>>,
    ) -> Result<Self, TableAuditError> {
        if arity == 0 {
            return Err(TableAuditError::EmptyLookupQuery);
        }
        for (tuple, values) in tuples.iter_mut().enumerate() {
            if values.len() != arity {
                return Err(TableAuditError::LookupTupleLength {
                    tuple,
                    expected: arity,
                    actual: values.len(),
                });
            }
            for value in values {
                *value = field.normalize(*value);
            }
        }
        tuples.sort_unstable();
        tuples.dedup();
        Ok(Self { tuples })
    }

    pub(super) fn contains(
        &self,
        tuple: &[u64],
        charge: &mut impl FnMut(usize) -> Result<(), GroebnerError>,
    ) -> Result<bool, GroebnerError> {
        charge(self.tuples.len().checked_ilog2().unwrap_or(0) as usize + 1)?;
        Ok(self
            .tuples
            .binary_search_by(|row| row.as_slice().cmp(tuple))
            .is_ok())
    }

    pub(super) fn equations(
        &self,
        ring: &FieldFiber,
        query: &[FqPolynomial],
        generators: &mut Vec<FqPolynomial>,
        work: &mut WorkBudget,
    ) -> Result<(), GroebnerError> {
        if self.tuples.is_empty() {
            generators.push(ring.polynomial([(ring.exponents(), 1)]));
            return Ok(());
        }
        // First restrict each component to its projection. On that domain
        // Lagrange basis products are 0/1 indicators for whole ordered tuples.
        let mut bases = Vec::new();
        for (column, polynomial) in query.iter().enumerate() {
            work.charge(self.tuples.len())?;
            let values = self
                .tuples
                .iter()
                .map(|tuple| tuple[column])
                .collect::<BTreeSet<_>>();
            let factors = values
                .into_iter()
                .map(|value| Ok((value, shifted(ring, polynomial, value, work)?)))
                .collect::<Result<Vec<_>, GroebnerError>>()?;
            generators.push(product(
                ring,
                factors.iter().map(|(_, factor)| factor),
                work,
            )?);
            if query.len() > 1 {
                bases.push(interpolation_basis(ring, &factors, work)?);
            }
        }
        if query.len() > 1 {
            generators.push(self.tuple_equation(ring, &bases, work)?);
        }
        Ok(())
    }

    fn tuple_equation(
        &self,
        ring: &FieldFiber,
        bases: &[BTreeMap<u64, FqPolynomial>],
        work: &mut WorkBudget,
    ) -> Result<FqPolynomial, GroebnerError> {
        let mut terms = vec![(ring.exponents(), ring.field().negate(1))];
        for tuple in &self.tuples {
            let indicator = product(
                ring,
                bases.iter().zip(tuple).map(|(basis, value)| &basis[value]),
                work,
            )?;
            work.charge(indicator.terms().len())?;
            terms.extend(
                indicator
                    .terms()
                    .map(|(powers, coefficient)| (powers.to_vec(), coefficient)),
            );
        }
        Ok(ring.polynomial(terms))
    }
}

fn shifted(
    ring: &FieldFiber,
    polynomial: &FqPolynomial,
    value: u64,
    work: &mut WorkBudget,
) -> Result<FqPolynomial, GroebnerError> {
    work.charge(polynomial.terms().len())?;
    Ok(ring.polynomial(
        polynomial
            .terms()
            .map(|(powers, coefficient)| (powers.to_vec(), coefficient))
            .chain([(ring.exponents(), ring.field().negate(value))]),
    ))
}

fn interpolation_basis(
    ring: &FieldFiber,
    factors: &[(u64, FqPolynomial)],
    work: &mut WorkBudget,
) -> Result<BTreeMap<u64, FqPolynomial>, GroebnerError> {
    let field = ring.field();
    factors
        .iter()
        .map(|(value, _)| {
            work.charge(factors.len())?;
            let others = factors.iter().filter(|(other, _)| value != other);
            let denominator = others.clone().fold(1, |acc, (other, _)| {
                field.multiply(acc, field.subtract(*value, *other))
            });
            let inverse = field
                .inverse(denominator)
                .expect("interpolation values are distinct");
            let numerator = product(ring, others.map(|(_, factor)| factor), work)?;
            work.charge(numerator.terms().len())?;
            let basis = ring.polynomial(numerator.terms().map(|(powers, coefficient)| {
                (powers.to_vec(), field.multiply(coefficient, inverse))
            }));
            Ok((*value, basis))
        })
        .collect()
}

fn product<'a>(
    ring: &FieldFiber,
    factors: impl IntoIterator<Item = &'a FqPolynomial>,
    work: &mut WorkBudget,
) -> Result<FqPolynomial, GroebnerError> {
    factors
        .into_iter()
        .try_fold(ring.polynomial([(ring.exponents(), 1)]), |left, right| {
            work.charge(1)?;
            for _ in left.terms() {
                work.charge(right.terms().len())?;
            }
            Ok(ring.polynomial(left.terms().flat_map(|(a, x)| {
                right.terms().map(move |(b, y)| {
                    let powers = a
                        .iter()
                        .zip(b)
                        .map(|(&l, &r)| ring.function_power(l, r))
                        .collect();
                    (powers, ring.field().multiply(x, y))
                })
            })))
        })
}
