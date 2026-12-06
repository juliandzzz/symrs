//! Sparse module division, labeled Buchberger completion, and induced Schreyer orders.

use std::cmp::Ordering;
use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Symbol;

use crate::polynomial::{Polynomial, PolynomialError};

use super::super::{error::CommutativeAlgebraError, ring};
use super::budget::Work;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Term {
    component: usize,
    powers: Vec<u32>,
}

#[derive(Default)]
pub(super) struct Vector(BTreeMap<Term, BigRational>);

struct BasisElement {
    value: Vector,
    lead: Term,
}

struct LabeledBasis {
    elements: Vec<BasisElement>,
    labels: Vec<Vector>,
    input_relations: Vec<Vector>,
}

pub(super) struct SchreyerBasis {
    elements: Vec<BasisElement>,
    order: Order,
}

pub(super) fn input_syzygies(
    input: &[Vector],
    variables: usize,
    work: &mut Work,
) -> Result<Vec<Vector>, CommutativeAlgebraError> {
    let order = Order::base(variables);
    let basis = buchberger(input, &order, work)?;
    // For F = GB and G = FA, every v in ker(F) is the lift A(Bv)
    // plus a combination of the input defects (I − AB)e_i.
    let mut relations = basis.input_relations;
    for relation in schreyer_relations(&basis.elements, &order, work)? {
        let lift = relation.apply(|i| &basis.labels[i], work)?;
        if !lift.is_zero() {
            relations.push(lift);
        }
    }
    for relation in &relations {
        require_zero(relation.apply(|i| &input[i], work)?)?;
    }
    Ok(relations)
}

impl SchreyerBasis {
    pub(super) fn initial(
        input: &[Vector],
        variables: usize,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let order = Order::base(variables);
        let basis = buchberger(input, &order, work)?;
        let elements = prune(basis.elements, work)?;
        for value in input {
            work.charge(value.0.len())?;
            let (remainder, _) = divide(Vector(value.0.clone()), &elements, &order, work)?;
            require_zero(remainder)?;
        }
        Ok(Self { elements, order })
    }

    pub(super) fn len(&self) -> usize {
        self.elements.len()
    }

    pub(super) fn vectors(&self) -> impl Iterator<Item = &Vector> {
        self.elements.iter().map(|element| &element.value)
    }

    pub(super) fn next(&self, work: &mut Work) -> Result<Self, CommutativeAlgebraError> {
        let order = self.order.induced(&self.elements, work)?;
        let mut elements = Vec::new();
        for relation in schreyer_relations(&self.elements, &self.order, work)? {
            require_zero(relation.apply(|i| &self.elements[i].value, work)?)?;
            elements.push(BasisElement::monic(relation, &order, work)?);
        }
        Ok(Self {
            elements: prune(elements, work)?,
            order,
        })
    }
}

fn buchberger(
    input: &[Vector],
    order: &Order,
    work: &mut Work,
) -> Result<LabeledBasis, CommutativeAlgebraError> {
    let mut basis = LabeledBasis {
        elements: Vec::new(),
        labels: Vec::new(),
        input_relations: Vec::new(),
    };
    for (index, value) in input.iter().enumerate() {
        work.charge(value.0.len())?;
        let (remainder, quotient) = divide(Vector(value.0.clone()), &basis.elements, order, work)?;
        // The input representation in G extends the quotient by c e_new when
        // the remainder is c g_new. Its lift is then e_i exactly; only zero
        // remainders produce a nonzero defect e_i − A(q_i).
        work.charge(order.variables.max(1))?;
        let seed = Vector::unit(order.variables, index);
        let label = basis.lift_difference(seed, &quotient, work)?;
        if remainder.is_zero() {
            basis.input_relations.push(label);
        } else {
            basis.adjoin(remainder, label, order, work)?;
        }
    }
    let mut j = 1;
    while j < basis.elements.len() {
        work.charge(j)?;
        for i in 0..j {
            let Some(seed) = s_pair(&basis.elements, i, j, work)? else {
                continue;
            };
            let difference = seed.apply(|k| &basis.elements[k].value, work)?;
            let (remainder, quotient) = divide(difference, &basis.elements, order, work)?;
            if !remainder.is_zero() {
                let seed = seed.apply(|k| &basis.labels[k], work)?;
                let label = basis.lift_difference(seed, &quotient, work)?;
                basis.adjoin(remainder, label, order, work)?;
            }
        }
        j += 1;
    }
    for (element, label) in basis.elements.iter().zip(&basis.labels) {
        if label.apply(|i| &input[i], work)?.0 != element.value.0 {
            return Err(CommutativeAlgebraError::Invariant(
                "invalid labeled Gröbner basis",
            ));
        }
    }
    Ok(basis)
}

impl LabeledBasis {
    fn lift_difference(
        &self,
        mut seed: Vector,
        quotient: &Vector,
        work: &mut Work,
    ) -> Result<Vector, CommutativeAlgebraError> {
        seed.subtract(quotient.apply(|i| &self.labels[i], work)?, work)?;
        Ok(seed)
    }

    fn adjoin(
        &mut self,
        mut value: Vector,
        mut label: Vector,
        order: &Order,
        work: &mut Work,
    ) -> Result<(), CommutativeAlgebraError> {
        let (lead, scale) = BasisElement::leading_scale(&value, order, work)?;
        value.scale(&scale, work)?;
        label.scale(&scale, work)?;
        self.elements.push(BasisElement { value, lead });
        self.labels.push(label);
        Ok(())
    }
}

fn schreyer_relations(
    elements: &[BasisElement],
    order: &Order,
    work: &mut Work,
) -> Result<Vec<Vector>, CommutativeAlgebraError> {
    let mut relations = Vec::new();
    // With later-position ties, (i,j) leads in j. Ordering by j then i gives
    // recursively strictly decreasing index tuples along the Schreyer construction.
    for j in 1..elements.len() {
        work.charge(j)?;
        for i in 0..j {
            let Some(mut seed) = s_pair(elements, i, j, work)? else {
                continue;
            };
            let difference = seed.apply(|k| &elements[k].value, work)?;
            let (remainder, quotient) = divide(difference, elements, order, work)?;
            require_zero(remainder)?;
            seed.subtract(quotient, work)?;
            relations.push(seed);
        }
    }
    Ok(relations)
}

fn s_pair(
    basis: &[BasisElement],
    i: usize,
    j: usize,
    work: &mut Work,
) -> Result<Option<Vector>, CommutativeAlgebraError> {
    let left = &basis[i].lead;
    let right = &basis[j].lead;
    if left.component != right.component {
        return Ok(None);
    }
    work.pair()?;
    work.charge(left.powers.len().max(1).saturating_mul(2))?;
    let multiplier = |a: &Term, b: &Term| {
        a.powers
            .iter()
            .zip(&b.powers)
            .map(|(&a, &b)| b.saturating_sub(a))
            .collect()
    };
    Ok(Some(Vector(BTreeMap::from([
        (
            Term {
                component: i,
                powers: multiplier(left, right),
            },
            BigRational::one(),
        ),
        (
            Term {
                component: j,
                powers: multiplier(right, left),
            },
            -BigRational::one(),
        ),
    ]))))
}

fn divide(
    mut dividend: Vector,
    basis: &[BasisElement],
    order: &Order,
    work: &mut Work,
) -> Result<(Vector, Vector), CommutativeAlgebraError> {
    let mut remainder = Vector::default();
    let mut quotient = Vector::default();
    while let Some((lead, coefficient)) = dividend.leading(order, work)? {
        work.charge(basis.len().saturating_mul(order.variables.max(1)))?;
        if let Some((index, divisor)) = basis.iter().enumerate().find(|(_, g)| g.lead.divides(lead))
        {
            let powers: Vec<_> = lead
                .powers
                .iter()
                .zip(&divisor.lead.powers)
                .map(|(a, b)| a - b)
                .collect();
            let coefficient = coefficient.clone();
            dividend.add_multiple(&divisor.value, &powers, &-&coefficient, work)?;
            quotient.add(
                Term {
                    component: index,
                    powers,
                },
                coefficient,
            );
        } else {
            let lead = lead.clone();
            let coefficient = dividend.0.remove(&lead).expect("leading term is present");
            remainder.add(lead, coefficient);
        }
    }
    Ok((remainder, quotient))
}

fn require_zero(value: Vector) -> Result<(), CommutativeAlgebraError> {
    if !value.is_zero() {
        return Err(CommutativeAlgebraError::Invariant(
            "Schreyer relation does not reduce to zero",
        ));
    }
    Ok(())
}

fn prune(
    elements: Vec<BasisElement>,
    work: &mut Work,
) -> Result<Vec<BasisElement>, CommutativeAlgebraError> {
    work.charge(elements.len().saturating_mul(elements.len()))?;
    let keep: Vec<_> = elements
        .iter()
        .enumerate()
        .map(|(i, a)| {
            !elements
                .iter()
                .enumerate()
                .any(|(j, b)| i != j && b.lead.divides(&a.lead) && (b.lead != a.lead || j < i))
        })
        .collect();
    Ok(elements
        .into_iter()
        .zip(keep)
        .filter_map(|(element, keep)| keep.then_some(element))
        .collect())
}

impl BasisElement {
    fn monic(
        mut value: Vector,
        order: &Order,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let (lead, scale) = Self::leading_scale(&value, order, work)?;
        value.scale(&scale, work)?;
        Ok(Self { value, lead })
    }

    fn leading_scale(
        value: &Vector,
        order: &Order,
        work: &mut Work,
    ) -> Result<(Term, BigRational), CommutativeAlgebraError> {
        let (lead, coefficient) =
            value
                .leading(order, work)?
                .ok_or(CommutativeAlgebraError::Invariant(
                    "zero Gröbner basis element",
                ))?;
        Ok((lead.clone(), coefficient.recip()))
    }
}

impl Vector {
    pub(super) fn polynomial(value: &Polynomial, variables: &[Symbol]) -> Self {
        Self(
            value
                .terms()
                .map(|(powers, coefficient)| {
                    (
                        Term {
                            component: 0,
                            powers: ring::exponents(value.variables(), powers, variables),
                        },
                        coefficient.clone(),
                    )
                })
                .collect(),
        )
    }

    pub(super) fn polynomials(
        &self,
        rows: usize,
        variables: &[Symbol],
        work: &mut Work,
    ) -> Result<Vec<Polynomial>, CommutativeAlgebraError> {
        work.charge(rows.saturating_add(self.0.len().saturating_mul(variables.len().max(1))))?;
        let mut entries = vec![Vec::new(); rows];
        for (term, coefficient) in &self.0 {
            entries[term.component].push((term.powers.clone(), coefficient.clone()));
        }
        entries
            .into_iter()
            .map(|terms| {
                if terms.is_empty() {
                    Ok(Polynomial::zero())
                } else {
                    ring::polynomial(variables, terms)
                }
            })
            .collect()
    }

    pub(super) fn homogeneous_shift(
        &self,
        target: &[u64],
    ) -> Result<Option<u64>, CommutativeAlgebraError> {
        let mut shift = None;
        for term in self.0.keys() {
            let degree = u64::try_from(term.degree() + u128::from(target[term.component]))
                .map_err(|_| PolynomialError::ExponentOverflow)?;
            if shift.is_some_and(|first| first != degree) {
                return Err(CommutativeAlgebraError::NonHomogeneous);
            }
            shift = Some(degree);
        }
        Ok(shift)
    }

    fn unit(variables: usize, component: usize) -> Self {
        Self(BTreeMap::from([(
            Term {
                component,
                powers: vec![0; variables],
            },
            BigRational::one(),
        )]))
    }

    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn leading(
        &self,
        order: &Order,
        work: &mut Work,
    ) -> Result<Option<(&Term, &BigRational)>, CommutativeAlgebraError> {
        work.charge(self.0.len().saturating_mul(order.variables.max(1)))?;
        Ok(self.0.iter().max_by(|(a, _), (b, _)| order.compare(a, b)))
    }

    fn apply<'a>(
        &self,
        columns: impl Fn(usize) -> &'a Self,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let mut result = Self::default();
        work.charge(self.0.len())?;
        for (term, coefficient) in &self.0 {
            result.add_multiple(columns(term.component), &term.powers, coefficient, work)?;
        }
        Ok(result)
    }

    fn add_multiple(
        &mut self,
        other: &Self,
        powers: &[u32],
        coefficient: &BigRational,
        work: &mut Work,
    ) -> Result<(), CommutativeAlgebraError> {
        work.charge(other.0.len().saturating_mul(powers.len().max(1)))?;
        for (term, factor) in &other.0 {
            let powers = powers
                .iter()
                .zip(&term.powers)
                .map(|(a, b)| a.checked_add(*b).ok_or(PolynomialError::ExponentOverflow))
                .collect::<Result<_, _>>()?;
            self.add(
                Term {
                    component: term.component,
                    powers,
                },
                coefficient * factor,
            );
        }
        Ok(())
    }

    fn subtract(&mut self, other: Self, work: &mut Work) -> Result<(), CommutativeAlgebraError> {
        work.charge(other.0.len())?;
        for (term, coefficient) in other.0 {
            self.add(term, -coefficient);
        }
        Ok(())
    }

    fn scale(
        &mut self,
        factor: &BigRational,
        work: &mut Work,
    ) -> Result<(), CommutativeAlgebraError> {
        if !factor.is_one() {
            work.charge(self.0.len())?;
            for coefficient in self.0.values_mut() {
                *coefficient *= factor;
            }
        }
        Ok(())
    }

    fn add(&mut self, term: Term, coefficient: BigRational) {
        match self.0.entry(term) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }
}

impl Term {
    fn degree(&self) -> u128 {
        self.powers.iter().copied().map(u128::from).sum()
    }

    fn divides(&self, other: &Self) -> bool {
        self.component == other.component
            && self.powers.iter().zip(&other.powers).all(|(a, b)| a <= b)
    }
}

struct Order {
    variables: usize,
    signatures: Vec<Signature>,
}

struct Signature {
    powers: Vec<u64>,
    degree: u128,
    positions: Vec<usize>,
}

impl Order {
    fn base(variables: usize) -> Self {
        Self {
            variables,
            signatures: vec![Signature {
                powers: vec![0; variables],
                degree: 0,
                positions: Vec::new(),
            }],
        }
    }

    fn induced(
        &self,
        basis: &[BasisElement],
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let mut signatures = Vec::new();
        for (index, element) in basis.iter().enumerate() {
            let lead = &element.lead;
            let lower = &self.signatures[lead.component];
            work.charge(self.variables.saturating_add(lower.positions.len()))?;
            let powers = lower
                .powers
                .iter()
                .zip(&lead.powers)
                .map(|(a, b)| {
                    a.checked_add(u64::from(*b))
                        .ok_or(PolynomialError::ExponentOverflow)
                })
                .collect::<Result<_, _>>()?;
            let mut positions = lower.positions.clone();
            positions.push(index);
            signatures.push(Signature {
                powers,
                degree: lower.degree + lead.degree(),
                positions,
            });
        }
        Ok(Self {
            variables: self.variables,
            signatures,
        })
    }

    fn compare(&self, a: &Term, b: &Term) -> Ordering {
        let left = &self.signatures[a.component];
        let right = &self.signatures[b.component];
        (left.degree + a.degree())
            .cmp(&(right.degree + b.degree()))
            .then_with(|| shifted_powers(a, left).cmp(shifted_powers(b, right)))
            .then_with(|| left.positions.cmp(&right.positions))
    }
}

fn shifted_powers<'a>(term: &'a Term, signature: &'a Signature) -> impl Iterator<Item = u128> + 'a {
    term.powers
        .iter()
        .zip(&signature.powers)
        .map(|(&a, &b)| u128::from(a) + u128::from(b))
}
