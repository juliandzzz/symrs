//! Modular F4 with an exact replay certificate and bounded multiprime lifting.

mod macaulay;
mod trace;

use std::collections::BTreeMap;

use crate::Zp64;
use crate::groebner::{monomial_lcm, relatively_prime};
use num_rational::BigRational;
use num_traits::Zero;

use self::macaulay::SymbolicPreprocessing;
use super::{GroebnerBasisError, GroebnerLimits, GroebnerResource, MonomialOrder, resource_error};
use crate::{Monomial, PackedMonomial, Polynomial, PolynomialError, Symbol};

type Terms<C> = Vec<(PackedMonomial, C)>;
type RationalInput = Vec<Terms<BigRational>>;

pub(super) fn compute(
    inputs: &[Polynomial],
    variables: &[Symbol],
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Option<Vec<Polynomial>>, GroebnerBasisError> {
    trace::lift(align_inputs(inputs, variables, order), order, limits).map(|basis| {
        basis.map(|rows| {
            rows.into_iter()
                .map(|row| row.into_polynomial(variables))
                .collect()
        })
    })
}

fn align_inputs(
    inputs: &[Polynomial],
    variables: &[Symbol],
    order: MonomialOrder,
) -> RationalInput {
    inputs
        .iter()
        .filter(|input| !input.is_zero())
        .map(|input| {
            let positions: Vec<_> = input
                .variables()
                .iter()
                .map(|v| variables.binary_search(v).expect("aligned variable"))
                .collect();
            let mut aligned = vec![0; variables.len()];
            let mut terms: Vec<_> = input
                .terms()
                .map(|(exponents, coeff)| {
                    for (&index, &exponent) in positions.iter().zip(exponents) {
                        aligned[index] = exponent;
                    }
                    (PackedMonomial::new(&aligned), coeff.clone())
                })
                .collect();
            terms.sort_unstable_by(|a, b| order.compare(&b.0, &a.0));
            terms
        })
        .collect()
}

#[derive(PartialEq, Eq)]
struct Row<C> {
    terms: Terms<C>,
    sugar: u64,
}

impl<C> Row<C> {
    fn new(terms: Terms<C>, sugar: u64) -> Self {
        debug_assert!(!terms.is_empty());
        Self { terms, sugar }
    }

    fn leading(&self) -> &PackedMonomial {
        &self.terms[0].0
    }

    fn shifted_sugar(&self, leading: &PackedMonomial) -> u64 {
        self.sugar
            .saturating_add(leading.total_degree() - self.leading().total_degree())
    }

    fn shifted_support(
        &self,
        shift: &PackedMonomial,
    ) -> impl Iterator<Item = Result<PackedMonomial, PolynomialError>> {
        self.terms
            .iter()
            .map(|(m, _)| m.mul(shift).ok_or(PolynomialError::ExponentOverflow))
    }
}

impl<C: Clone> Row<C> {
    fn shifted(&self, shift: &PackedMonomial) -> Result<Terms<C>, PolynomialError> {
        self.shifted_support(shift)
            .zip(&self.terms)
            .map(|(m, (_, c))| Ok((m?, c.clone())))
            .collect()
    }
}

impl Row<BigRational> {
    fn into_polynomial(self, variables: &[Symbol]) -> Polynomial {
        super::canonical_support(Polynomial {
            variables: variables.to_vec(),
            terms: self
                .terms
                .into_iter()
                .map(|(m, c)| (Monomial(m.exponents().collect()), c))
                .collect(),
        })
    }
}

fn pair_rows<F: Field>(
    field: F,
    basis: &[Row<F::Coefficient>],
    pairs: &[Pair],
    order: MonomialOrder,
    budget: &Budget,
) -> Result<Vec<Terms<F::Coefficient>>, Error> {
    let one = field
        .image(&BigRational::from_integer(1.into()))
        .expect("one in any field");
    pairs
        .iter()
        .map(|pair| {
            let [(left, a), (right, b)] = pair.multiples(basis);
            let left = basis[left].shifted(&a)?;
            let right = basis[right].shifted(&b)?;
            let mut a = left.into_iter().skip(1).peekable();
            let mut b = right.into_iter().skip(1).peekable();
            let mut result = Vec::new();
            while let (Some((ma, _)), Some((mb, _))) = (a.peek(), b.peek()) {
                match order.compare(ma, mb) {
                    std::cmp::Ordering::Greater => result.extend(a.next()),
                    compare => {
                        let (m, cb) = b.next().expect("peeked right term");
                        let ca = compare
                            .is_eq()
                            .then(|| a.next().expect("peeked left term").1);
                        let c = field.subtract_product(ca, &one, &cb);
                        if !field.is_zero(&c) {
                            result.push((m, c));
                        }
                    }
                }
            }
            result.extend(a);
            result.extend(b.map(|(m, c)| (m, field.subtract_product(None, &one, &c))));
            budget.terms(result.len())?;
            for (_, c) in &result {
                budget.bits(field.bits(c))?;
            }
            Ok(result)
        })
        .collect()
}

fn reduced<F: Field>(
    field: F,
    basis: Vec<Row<F::Coefficient>>,
    order: MonomialOrder,
    budget: &mut Budget,
) -> Result<Vec<Row<F::Coefficient>>, Error> {
    let leaders: Vec<_> = basis.iter().map(|row| row.leading().clone()).collect();
    let minimal: Vec<_> = basis
        .into_iter()
        .enumerate()
        .filter_map(|(i, row)| {
            let head = row.leading();
            let redundant = leaders
                .iter()
                .enumerate()
                .any(|(j, div)| (div != head || j < i) && head.div_exact(div).is_some());
            (!redundant).then_some(row)
        })
        .collect();

    let mut output = Vec::with_capacity(minimal.len());
    for (i, row) in minimal.iter().enumerate() {
        let targets = vec![row.terms.clone()];
        let plan =
            SymbolicPreprocessing::learn(order, &targets, &minimal, Some(i), row.sugar, budget)?;
        let [reduced]: [_; 1] = plan
            .echelon(field, &minimal, targets, budget)?
            .rows
            .try_into()
            .ok()
            .expect("minimal basis row survives interreduction");
        assert_eq!(
            reduced.leading(),
            row.leading(),
            "interreduction preserves minimal leading terms"
        );
        output.push(reduced);
    }
    output.sort_unstable_by(|a, b| order.compare(a.leading(), b.leading()));
    Ok(output)
}

enum Error {
    Algebra(GroebnerBasisError),
    TraceMismatch,
}

impl From<GroebnerBasisError> for Error {
    fn from(error: GroebnerBasisError) -> Self {
        Self::Algebra(error)
    }
}

impl From<PolynomialError> for Error {
    fn from(error: PolynomialError) -> Self {
        GroebnerBasisError::from(error).into()
    }
}

#[derive(Clone, Copy)]
struct Budget {
    limits: GroebnerLimits,
    pairs: usize,
    steps: usize,
    basis_terms: usize,
}

impl Budget {
    fn new(limits: GroebnerLimits) -> Self {
        Self {
            limits,
            pairs: 0,
            steps: 0,
            basis_terms: 0,
        }
    }

    fn pairs(&mut self, added: usize) -> Result<(), Error> {
        Self::charge(
            &mut self.pairs,
            added,
            self.limits.max_critical_pairs,
            GroebnerResource::CriticalPairs,
        )
    }

    fn steps(&mut self, added: usize) -> Result<(), Error> {
        Self::charge(
            &mut self.steps,
            added,
            self.limits.max_reduction_steps,
            GroebnerResource::ReductionSteps,
        )
    }

    fn step_count(&self) -> usize {
        self.steps
    }

    fn add_basis_terms(&mut self, added: usize) -> Result<(), Error> {
        Self::charge(
            &mut self.basis_terms,
            added,
            self.limits.max_total_basis_terms,
            GroebnerResource::BasisTerms,
        )
    }

    fn matrix(&self, terms: usize) -> Result<(), Error> {
        Self::bound(
            terms,
            self.limits.max_total_basis_terms,
            GroebnerResource::BasisTerms,
        )
    }

    fn terms(&self, terms: usize) -> Result<(), Error> {
        Self::bound(
            terms,
            self.limits.max_terms_per_polynomial,
            GroebnerResource::PolynomialTerms,
        )
    }

    fn bits(&self, bits: u64) -> Result<(), Error> {
        let limit = self.limits.max_coefficient_bits;
        if bits > limit {
            return Err(GroebnerBasisError::ResourceLimit {
                resource: GroebnerResource::CoefficientBits,
                limit,
            }
            .into());
        }
        Ok(())
    }

    fn charge(
        tally: &mut usize,
        added: usize,
        limit: usize,
        resource: GroebnerResource,
    ) -> Result<(), Error> {
        let sum = tally
            .checked_add(added)
            .ok_or_else(|| resource_error(resource, limit))?;
        Self::bound(sum, limit, resource)?;
        *tally = sum;
        Ok(())
    }

    fn bound(value: usize, limit: usize, resource: GroebnerResource) -> Result<(), Error> {
        if value > limit {
            return Err(resource_error(resource, limit).into());
        }
        Ok(())
    }
}

trait Field: Copy + Sync {
    type Coefficient: Clone + Send + Sync;

    fn image(self, value: &BigRational) -> Option<Self::Coefficient>;
    fn is_zero(self, value: &Self::Coefficient) -> bool;
    fn multiply(self, a: &Self::Coefficient, b: &Self::Coefficient) -> Self::Coefficient;
    fn subtract_product(
        self,
        a: Option<Self::Coefficient>,
        b: &Self::Coefficient,
        c: &Self::Coefficient,
    ) -> Self::Coefficient;
    fn inverse(self, value: &Self::Coefficient) -> Self::Coefficient;
    fn bits(self, value: &Self::Coefficient) -> u64;
}

impl Field for Zp64 {
    type Coefficient = u64;

    fn image(self, value: &BigRational) -> Option<u64> {
        self.div(
            self.reduce_bigint(value.numer()),
            self.reduce_bigint(value.denom()),
        )
    }

    fn is_zero(self, value: &u64) -> bool {
        *value == 0
    }

    fn multiply(self, a: &u64, b: &u64) -> u64 {
        self.mul(*a, *b)
    }

    fn subtract_product(self, a: Option<u64>, b: &u64, c: &u64) -> u64 {
        self.sub(a.unwrap_or(0), self.mul(*b, *c))
    }

    fn inverse(self, value: &u64) -> u64 {
        self.inv(*value).expect("nonzero field pivot")
    }

    fn bits(self, _: &u64) -> u64 {
        0
    }
}

#[derive(Clone, Copy)]
struct RationalField;

impl Field for RationalField {
    type Coefficient = BigRational;

    fn image(self, value: &BigRational) -> Option<BigRational> {
        Some(value.clone())
    }

    fn is_zero(self, value: &BigRational) -> bool {
        value.is_zero()
    }

    fn multiply(self, a: &BigRational, b: &BigRational) -> BigRational {
        a * b
    }

    fn subtract_product(
        self,
        a: Option<BigRational>,
        b: &BigRational,
        c: &BigRational,
    ) -> BigRational {
        let product = b * c;
        a.map_or_else(|| -&product, |a| a - &product)
    }

    fn inverse(self, value: &BigRational) -> BigRational {
        value.recip()
    }

    fn bits(self, value: &BigRational) -> u64 {
        value.numer().bits().max(value.denom().bits())
    }
}

#[derive(Clone)]
struct Pair {
    left: usize,
    right: usize,
    lcm: PackedMonomial,
}

impl Pair {
    fn multiples<C>(&self, basis: &[Row<C>]) -> [(usize, PackedMonomial); 2] {
        [self.left, self.right].map(|index| {
            let shift = self
                .lcm
                .div_exact(basis[index].leading())
                .expect("LCM is a multiple");
            (index, shift)
        })
    }
}

#[derive(Default)]
struct Pairs(BTreeMap<u64, Vec<Pair>>);

impl Pairs {
    fn install<C>(
        &mut self,
        basis: &[Row<C>],
        right: usize,
        budget: &mut Budget,
    ) -> Result<(), Error> {
        budget.pairs(right)?;
        let leading = basis[right].leading();
        // An existing pair can be replaced only by two *strictly* smaller LCMs.
        self.0.retain(|_, batch| {
            batch.retain(|pair| {
                pair.lcm.div_exact(leading).is_none()
                    || monomial_lcm(basis[pair.left].leading(), leading) == pair.lcm
                    || monomial_lcm(basis[pair.right].leading(), leading) == pair.lcm
            });
            !batch.is_empty()
        });

        let mut candidates: Vec<_> = (0..right)
            .map(|left| {
                let left_leading = basis[left].leading();
                let lcm = monomial_lcm(left_leading, leading);
                (
                    lcm.total_degree(),
                    !relatively_prime(left_leading, leading),
                    left,
                    lcm,
                )
            })
            .collect();
        candidates.sort_unstable();
        let mut minimal = Vec::<PackedMonomial>::new();
        for (_, non_product, left, lcm) in candidates {
            // A product pair can witness the chain criterion even when it is
            // itself discarded; prefer it when two new pairs have the same LCM.
            if minimal.iter().any(|m| lcm.div_exact(m).is_some()) {
                continue;
            }
            minimal.push(lcm.clone());
            if non_product {
                let sugar = basis[left]
                    .shifted_sugar(&lcm)
                    .max(basis[right].shifted_sugar(&lcm));
                self.0
                    .entry(sugar)
                    .or_default()
                    .push(Pair { left, right, lcm });
            }
        }
        Ok(())
    }

    fn next_batch(&mut self) -> Option<(u64, Vec<Pair>)> {
        self.0.pop_first()
    }
}
