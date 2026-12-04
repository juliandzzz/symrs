//! Replay uses the learned pair batches, symbolic columns, and target pivot positions.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;

use super::field::{Field, RationalField};
use super::macaulay::{Echelon, SymbolicPreprocessing};
use super::pairs::{Pair, Pairs};
use super::{Budget, Error, RationalInput, Row, Terms, pair_rows, reduced};
use crate::groebner::{GroebnerBasisError, GroebnerLimits, MonomialOrder};
use crate::{PackedMonomial, Zp64, crt_bigint, large_primes, reconstruct_rational};

// Limit work on speculative images; the exact fallback has no prime budget.
const PRIME_ATTEMPTS: usize = 8;

pub(super) fn lift(
    inputs: RationalInput,
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Option<Vec<Row<BigRational>>>, GroebnerBasisError> {
    let mut anchor: Option<Anchor> = None;
    for prime in large_primes(PRIME_ATTEMPTS) {
        let field = Zp64::new(prime).expect("prime iterator supplies prime characteristics");
        let image = match import(field, &inputs, &mut Budget::new(limits)) {
            Ok(image) => image,
            Err(Error::TraceMismatch) => continue,
            Err(Error::Algebra(error)) => return Err(error),
        };
        if let Some(anchor) = &mut anchor {
            let image = match anchor.trace.replay(field, image, order, limits) {
                Ok(image) => image,
                Err(Error::TraceMismatch) => continue,
                Err(Error::Algebra(error)) => return Err(error),
            };
            anchor.residues.merge(image, prime);
            if let Some(lifted) = anchor.residues.reconstruct(order)
                && anchor
                    .exact
                    .iter()
                    .zip(&lifted)
                    .all(|(expect, actual)| expect.terms == actual.terms)
            {
                return Ok(Some(lifted));
            }
        } else {
            match Anchor::learn(field, image, &inputs, order, limits) {
                Ok(learned) => anchor = Some(learned),
                Err(Error::TraceMismatch) => continue,
                Err(Error::Algebra(error)) => return Err(error),
            }
        }
    }
    Ok(anchor.map(|anchor| anchor.exact))
}

struct Anchor {
    exact: Vec<Row<BigRational>>,
    trace: Trace,
    residues: Residues,
}

impl Anchor {
    fn learn(
        field: Zp64,
        image: Vec<Row<u64>>,
        input: &RationalInput,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<Self, Error> {
        let (trace, image) = Trace::learn(field, image, order, limits)?;
        let exact_input = import(RationalField, input, &mut Budget::new(limits))?;
        // All exact replay rows are rational combinations of monomial multiples
        // of the inputs, proving G ⊆ I. Each consumed pair has a standard
        // representation: fixed and Gaussian pivots replace terms only by
        // smaller terms. A replay checks *all* target rows including zero rows;
        // pair installation depends only on the matched monomials, so the
        // complete replay proves the Buchberger criterion over Q. Equality
        // with that result, never agreement across
        // primes alone, is required before accepting a reconstructed candidate.
        let exact = trace.replay(RationalField, exact_input, order, limits)?;
        let residues = Residues::single(image, field.characteristic());
        Ok(Self {
            exact,
            trace,
            residues,
        })
    }
}

struct Trace {
    input_heads: Vec<PackedMonomial>,
    batches: Vec<Batch>,
    staircase: Vec<PackedMonomial>,
}

struct Batch {
    pairs: Vec<Pair>,
    symbolic: SymbolicPreprocessing,
    pivots: Vec<(usize, usize)>,
}

impl Trace {
    fn learn(
        field: Zp64,
        mut basis: Vec<Row<u64>>,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<(Self, Vec<Row<u64>>), Error> {
        let input_heads = heads(&basis);
        let mut budget = Budget::new(limits);
        budget.add_basis_terms(basis.iter().map(|row| row.terms.len()).sum())?;
        let mut pairs = Pairs::default();
        let mut batches = Vec::new();
        if !has_unit(&basis) {
            for i in 1..basis.len() {
                pairs.install(&basis, i, &mut budget)?;
            }
            while let Some((sugar, batch)) = pairs.next_batch() {
                let targets = pair_rows(field, &basis, &batch, order, &budget)?;
                let symbolic = SymbolicPreprocessing::learn(
                    order,
                    &targets,
                    &basis,
                    None,
                    sugar,
                    &mut budget,
                )?;
                let Echelon { rows, pivots } =
                    symbolic.echelon(field, &basis, targets, &mut budget)?;
                let old_len = basis.len();
                extend(&mut basis, rows, &mut budget)?;
                batches.push(Batch {
                    pairs: batch,
                    symbolic,
                    pivots,
                });
                if has_unit(&basis[old_len..]) {
                    break;
                }
                for i in old_len..basis.len() {
                    pairs.install(&basis, i, &mut budget)?;
                }
            }
        }
        let image = reduced(field, basis, order, &mut budget)?;
        let staircase = heads(&image);
        Ok((
            Self {
                input_heads,
                batches,
                staircase,
            },
            image,
        ))
    }

    fn replay<F: Field>(
        &self,
        field: F,
        mut basis: Vec<Row<F::Coefficient>>,
        order: MonomialOrder,
        limits: GroebnerLimits,
    ) -> Result<Vec<Row<F::Coefficient>>, Error> {
        if heads(&basis) != self.input_heads {
            return Err(Error::TraceMismatch);
        }
        let mut budget = Budget::new(limits);
        budget.add_basis_terms(basis.iter().map(|row| row.terms.len()).sum())?;
        for batch in &self.batches {
            let targets = pair_rows(field, &basis, &batch.pairs, order, &budget)?;
            let Echelon { rows, pivots } =
                batch
                    .symbolic
                    .echelon(field, &basis, targets, &mut budget)?;
            if pivots != batch.pivots {
                return Err(Error::TraceMismatch);
            }
            extend(&mut basis, rows, &mut budget)?;
        }
        let image = reduced(field, basis, order, &mut budget)?;
        if heads(&image) != self.staircase {
            return Err(Error::TraceMismatch);
        }
        Ok(image)
    }
}

fn import<F: Field>(
    field: F,
    input: &RationalInput,
    budget: &mut Budget,
) -> Result<Vec<Row<F::Coefficient>>, Error> {
    input
        .iter()
        .map(|row| {
            budget.terms(row.len())?;
            let mut image = Vec::with_capacity(row.len());
            for (i, (m, c)) in row.iter().enumerate() {
                let c = field.image(c).ok_or(Error::TraceMismatch)?;
                if !field.is_zero(&c) {
                    budget.bits(field.bits(&c))?;
                    image.push((m.clone(), c));
                } else if i == 0 {
                    return Err(Error::TraceMismatch);
                }
            }
            let inverse = field.inverse(&image[0].1);
            for (_, c) in &mut image {
                *c = field.multiply(c, &inverse);
                budget.bits(field.bits(c))?;
            }
            // Use the input sugar even if a tail vanishes modulo this prime.
            let sugar = row
                .iter()
                .map(|(m, _)| m.total_degree())
                .max()
                .expect("nonzero input");
            Ok(Row::new(image, sugar))
        })
        .collect()
}

fn heads<C>(basis: &[Row<C>]) -> Vec<PackedMonomial> {
    basis.iter().map(|row| row.leading().clone()).collect()
}

fn has_unit<C>(basis: &[Row<C>]) -> bool {
    basis.iter().any(|row| row.leading().total_degree() == 0)
}

fn extend<C>(basis: &mut Vec<Row<C>>, rows: Vec<Row<C>>, budget: &mut Budget) -> Result<(), Error> {
    for row in rows {
        budget.add_basis_terms(row.terms.len())?;
        basis.push(row);
    }
    Ok(())
}

struct Residues {
    modulus: BigInt,
    rows: Vec<BTreeMap<PackedMonomial, BigInt>>,
}

impl Residues {
    fn single(image: Vec<Row<u64>>, prime: u64) -> Self {
        let rows = image
            .into_iter()
            .map(|row| row.terms.into_iter().map(|(m, c)| (m, c.into())).collect())
            .collect();
        Self {
            modulus: prime.into(),
            rows,
        }
    }

    fn merge(&mut self, image: Vec<Row<u64>>, prime: u64) {
        let prime = BigInt::from(prime);
        for (lifted, image) in self.rows.iter_mut().zip(image) {
            let mut image: BTreeMap<_, _> = image.terms.into_iter().collect();
            for (monomial, residue) in lifted.iter_mut() {
                let other = image.remove(monomial).unwrap_or(0);
                *residue = combine(std::mem::take(residue), &self.modulus, other, &prime);
            }
            for (monomial, other) in image {
                lifted.insert(monomial, combine(0.into(), &self.modulus, other, &prime));
            }
        }
        self.modulus *= prime;
    }

    fn reconstruct(&self, order: MonomialOrder) -> Option<Vec<Row<BigRational>>> {
        self.rows
            .iter()
            .map(|row| {
                let mut terms: Terms<_> = row
                    .iter()
                    .map(|(m, residue)| {
                        reconstruct_rational(residue, &self.modulus).map(|c| (m.clone(), c))
                    })
                    .collect::<Option<_>>()?;
                terms.sort_unstable_by(|a, b| order.compare(&b.0, &a.0));
                let degree = terms[0].0.total_degree();
                Some(Row::new(terms, degree))
            })
            .collect()
    }
}

fn combine(residue: BigInt, modulus: &BigInt, other: u64, prime: &BigInt) -> BigInt {
    crt_bigint(&[(residue, modulus.clone()), (other.into(), prime.clone())])
        .expect("distinct primes have coprime moduli")
        .0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_rejects_an_unlucky_small_prime_where_a_pivot_vanishes() {
        let order = MonomialOrder::Grevlex;
        let limits = GroebnerLimits::default();
        let lucky = Zp64::new(5).unwrap();
        let unlucky = Zp64::new(3).unwrap();
        let x = PackedMonomial::new(&[1, 0]);
        let y = PackedMonomial::new(&[0, 1]);
        let integer = |n: i32| BigRational::from_integer(n.into());
        // The S-pair is −3y: ranks agree until that pivot is processed.
        let input = vec![
            vec![(x.clone(), integer(1)), (y.clone(), integer(1))],
            vec![(x, integer(1)), (y, integer(4))],
        ];
        let image = import(lucky, &input, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("valid modular inputs"));
        let (trace, _) = Trace::learn(lucky, image, order, limits)
            .unwrap_or_else(|_| panic!("valid learned trace"));
        let image = import(unlucky, &input, &mut Budget::new(limits))
            .unwrap_or_else(|_| panic!("input heads survive"));
        assert!(matches!(
            trace.replay(unlucky, image, order, limits),
            Err(Error::TraceMismatch)
        ));
    }
}
