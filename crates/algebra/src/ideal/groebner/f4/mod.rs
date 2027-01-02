//! Modular F4 with a complete rational replay certificate.

mod macaulay;
mod parametric;
pub use parametric::ParametricIdeal;
mod sampling;
mod trace;

use std::collections::BTreeMap;

use crate::Zp64;
use crate::groebner::{monomial_lcm, relatively_prime};

use num_rational::BigRational;
use num_traits::{One, Zero};

use self::macaulay::{Elimination, SymbolicPreprocessing};
use super::{GroebnerBasisError, GroebnerLimits, GroebnerResource, MonomialOrder, resource_error};
use crate::{Monomial, PackedMonomial, Polynomial, PolynomialError, Symbol};

type SparseRow<C> = Vec<(usize, C)>;
type Terms<C> = Vec<(PackedMonomial, C)>;
type RationalInput = Vec<Terms<BigRational>>;

pub(super) fn compute(
    inputs: &[Polynomial],
    variables: &[Symbol],
    order: MonomialOrder,
    limits: GroebnerLimits,
) -> Result<Vec<Polynomial>, GroebnerBasisError> {
    let rows = trace::lift(align_inputs(inputs, variables, order), order, limits)?;
    Ok(rows
        .into_iter()
        .map(|row| row.into_polynomial(variables))
        .collect())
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

#[derive(Clone, Debug, PartialEq, Eq)]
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

// Learned merge of the two monomial-shifted tails. Cancelled slots matter:
// a coefficient erased at the learning prime can reappear on replay.
#[derive(Clone, Copy)]
enum Merge {
    Left,
    Right,
    Difference,
    Cancelled,
}

struct Recipe {
    left: usize,
    right: usize,
    merge: Vec<Merge>,
}

impl Recipe {
    fn stream(
        &self,
        field: Zp64,
        basis: &[Row<u64>],
        columns: &[usize],
        mut emit: impl FnMut(usize, u64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut a = basis[self.left].terms[1..].iter().map(|t| t.1);
        let mut b = basis[self.right].terms[1..].iter().map(|t| t.1);
        let mut columns = columns.iter();
        for step in &self.merge {
            let c = match step {
                Merge::Left => a.next().expect("checked left support"),
                Merge::Right => field.neg(b.next().expect("checked right support")),
                Merge::Difference | Merge::Cancelled => field.sub(
                    a.next().expect("checked left support"),
                    b.next().expect("checked right support"),
                ),
            };
            if (c == 0) != matches!(step, Merge::Cancelled) {
                return Err(Error::TraceMismatch);
            }
            if c != 0 {
                emit(*columns.next().expect("one column per surviving term"), c)?;
            }
        }
        Ok(())
    }
}

fn pair_rows<F: Field>(
    field: F,
    basis: &[Row<F::Coefficient>],
    pairs: &[Pair],
    order: MonomialOrder,
    budget: &Budget,
    mut recipes: Option<&mut Vec<Recipe>>,
) -> Result<Vec<Terms<F::Coefficient>>, Error> {
    let one = field.image(&BigRational::one()).expect("one in any field");
    let mut targets = Vec::with_capacity(pairs.len());
    for pair in pairs {
        symrs_core::check_cancelled()?;
        let [(left, a), (right, b)] = pair.multiples(basis);
        let mut merge = Vec::new();
        let mut record = |op| {
            if recipes.is_some() {
                merge.push(op);
            }
        };
        let mut a = basis[left].shifted(&a)?.into_iter().skip(1).peekable();
        let mut b = basis[right].shifted(&b)?.into_iter().skip(1).peekable();
        let mut terms = Vec::new();
        while let (Some((ma, _)), Some((mb, _))) = (a.peek(), b.peek()) {
            match order.compare(ma, mb) {
                std::cmp::Ordering::Greater => {
                    record(Merge::Left);
                    terms.extend(a.next());
                }
                compare => {
                    let (m, cb) = b.next().expect("peeked right term");
                    let ca = compare
                        .is_eq()
                        .then(|| a.next().expect("peeked left term").1);
                    let c = field.subtract_product(ca, &one, &cb)?;
                    record(if !compare.is_eq() {
                        Merge::Right
                    } else if field.is_zero(&c) {
                        Merge::Cancelled
                    } else {
                        Merge::Difference
                    });
                    if !field.is_zero(&c) {
                        terms.push((m, c));
                    }
                }
            }
        }
        if recipes.is_some() {
            merge.extend(std::iter::repeat_n(Merge::Left, a.len()));
            merge.extend(std::iter::repeat_n(Merge::Right, b.len()));
        }
        if let Some(recipes) = recipes.as_deref_mut() {
            recipes.push(Recipe { left, right, merge });
        }
        terms.extend(a);
        for (m, c) in b {
            terms.push((m, field.subtract_product(None, &one, &c)?));
        }
        budget.terms(terms.len())?;
        for (_, c) in &terms {
            field.check(c, budget)?;
        }
        targets.push(terms);
    }
    Ok(targets)
}

fn minimal_indices<C>(basis: &[Row<C>], order: MonomialOrder) -> Result<Vec<usize>, Error> {
    let mut minimal = Vec::new();
    for (i, row) in basis.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let head = row.leading();
        let redundant = basis.iter().enumerate().any(|(j, div)| {
            (div.leading() != head || j < i) && head.div_exact(div.leading()).is_some()
        });
        if !redundant {
            minimal.push(i);
        }
    }
    minimal.sort_unstable_by(|&i, &j| order.compare(basis[i].leading(), basis[j].leading()));
    Ok(minimal)
}

fn select<C>(basis: Vec<Row<C>>, indices: &[usize]) -> Vec<Row<C>> {
    let mut rows: Vec<_> = basis.into_iter().map(Some).collect();
    indices
        .iter()
        .map(|&i| rows[i].take().expect("distinct surviving rows"))
        .collect()
}

fn reduced<F: Field>(
    field: F,
    minimal: &[Row<F::Coefficient>],
    plans: &[SymbolicPreprocessing],
    budget: &mut Budget,
) -> Result<Vec<Row<F::Coefficient>>, Error>
where
    SymbolicPreprocessing: Elimination<F>,
{
    if minimal.len() != plans.len() {
        return Err(Error::TraceMismatch);
    }
    let mut output = Vec::with_capacity(minimal.len());
    for (row, plan) in minimal.iter().zip(plans) {
        symrs_core::check_cancelled()?;
        let targets = vec![row.terms.clone()];
        let [reduced]: [_; 1] = plan
            .echelon(field, minimal, targets, budget)?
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
    Ok(output)
}

#[derive(Debug)]
enum Error {
    Algebra(GroebnerBasisError),
    TraceMismatch,
}

impl From<GroebnerBasisError> for Error {
    fn from(error: GroebnerBasisError) -> Self {
        Self::Algebra(error)
    }
}

impl From<symrs_core::Cancelled> for Error {
    fn from(error: symrs_core::Cancelled) -> Self {
        GroebnerBasisError::from(error).into()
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
            self.limits.max_matrix_terms,
            GroebnerResource::MatrixTerms,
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
        symrs_core::check_cancelled()?;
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
    fn checked_difference(
        self,
        current: Option<Self::Coefficient>,
        factor: &Self::Coefficient,
        value: &Self::Coefficient,
        budget: &Budget,
    ) -> Result<Option<Self::Coefficient>, Error> {
        let result = self.subtract_product(current, factor, value)?;
        if self.is_zero(&result) {
            return Ok(None);
        }
        self.check(&result, budget)?;
        Ok(Some(result))
    }

    fn image(self, value: &BigRational) -> Option<Self::Coefficient>;
    fn normalize<M>(
        self,
        row: &mut [(M, Self::Coefficient)],
        budget: &Budget,
    ) -> Result<(), Error> {
        if !self.is_one(&row[0].1) {
            let inverse = self.inverse(&row[0].1)?;
            for (_, c) in row {
                *c = self.multiply(c, &inverse)?;
                self.check(c, budget)?;
            }
        }
        Ok(())
    }

    fn is_one(self, value: &Self::Coefficient) -> bool;
    fn is_zero(self, value: &Self::Coefficient) -> bool;
    fn multiply(
        self,
        a: &Self::Coefficient,
        b: &Self::Coefficient,
    ) -> Result<Self::Coefficient, Error>;
    fn subtract_product(
        self,
        a: Option<Self::Coefficient>,
        b: &Self::Coefficient,
        c: &Self::Coefficient,
    ) -> Result<Self::Coefficient, Error>;
    fn inverse(self, value: &Self::Coefficient) -> Result<Self::Coefficient, Error>;
    fn bits(self, value: &Self::Coefficient) -> u64;

    fn check(self, value: &Self::Coefficient, budget: &Budget) -> Result<(), Error> {
        budget.bits(self.bits(value))
    }
}

impl Field for Zp64 {
    type Coefficient = u64;

    fn image(self, value: &BigRational) -> Option<u64> {
        self.reduce_rational(value)
    }

    fn is_one(self, value: &u64) -> bool {
        *value == 1
    }

    fn is_zero(self, value: &u64) -> bool {
        *value == 0
    }

    fn multiply(self, a: &u64, b: &u64) -> Result<u64, Error> {
        Ok(self.mul(*a, *b))
    }

    fn subtract_product(self, a: Option<u64>, b: &u64, c: &u64) -> Result<u64, Error> {
        Ok(self.sub(a.unwrap_or(0), self.mul(*b, *c)))
    }

    fn inverse(self, value: &u64) -> Result<u64, Error> {
        self.inv(*value).ok_or(Error::TraceMismatch)
    }

    fn bits(self, _: &u64) -> u64 {
        0
    }
}

#[derive(Clone, Copy)]
struct RationalField;

// Exact coefficient domains check growth at every substitution.
trait ExactField: Field {}

impl ExactField for RationalField {}

impl Field for RationalField {
    type Coefficient = BigRational;
    fn image(self, value: &BigRational) -> Option<BigRational> {
        Some(value.clone())
    }

    fn is_one(self, value: &BigRational) -> bool {
        value.is_one()
    }

    fn is_zero(self, value: &BigRational) -> bool {
        value.is_zero()
    }

    fn multiply(self, a: &BigRational, b: &BigRational) -> Result<BigRational, Error> {
        Ok(if a.is_one() {
            b.clone()
        } else if b.is_one() {
            a.clone()
        } else if a.is_integer() && b.is_integer() {
            BigRational::from_integer(a.numer() * b.numer())
        } else {
            a * b
        })
    }

    fn subtract_product(
        self,
        a: Option<BigRational>,
        b: &BigRational,
        c: &BigRational,
    ) -> Result<BigRational, Error> {
        if b.is_integer() && c.is_integer() && a.as_ref().is_none_or(BigRational::is_integer) {
            let product = b.numer() * c.numer();
            return Ok(BigRational::from_integer(match a {
                Some(a) => a.into_raw().0 - product,
                None => -product,
            }));
        }
        let product = self.multiply(b, c)?;
        Ok(match a {
            Some(a) => a - product,
            None => -product,
        })
    }

    fn inverse(self, value: &BigRational) -> Result<BigRational, Error> {
        Ok(value.recip())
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
            symrs_core::check_cancelled()?;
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
