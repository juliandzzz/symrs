//! Sparse module division, labeled Buchberger completion, and induced Schreyer orders.

use std::cmp::Ordering;
use std::collections::{BTreeMap, btree_map::Entry};

use crate::{
    PackedMonomial, Polynomial, PolynomialError, RationalField, RationalFunction,
    RationalFunctionField, Symbol,
};

use super::super::{error::CommutativeAlgebraError, ring};
use super::{budget::Work, field::Field};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Term {
    component: usize,
    powers: Vec<u32>,
}

pub(super) struct Vector<F: Field>(BTreeMap<Term, F::Element>);

struct BasisElement<F: Field> {
    value: Vector<F>,
    lead: Term,
}

struct LabeledBasis<F: Field> {
    elements: Vec<BasisElement<F>>,
    labels: Vec<Vector<F>>,
    active: Vec<bool>,
}

pub(super) struct SchreyerBasis<F: Field> {
    elements: Vec<BasisElement<F>>,
    order: Order,
}

struct CriticalPair {
    left: usize,
    right: usize,
    lcm: Term,
}

pub(super) fn input_syzygies<F: Field>(
    input: &[Vector<F>],
    variables: usize,
    work: &mut Work,
) -> Result<Vec<Vector<F>>, CommutativeAlgebraError> {
    if let Some(relations) = try_lex_coprime_syzygies(input, variables, work)? {
        return Ok(relations);
    }
    let order = Order::base(variables);
    let basis = buchberger(input, &order, true, work)?;
    let PrunedBasis { elements, labels } = prune_labeled(basis.elements, basis.labels, work)?;
    for (element, label) in elements.iter().zip(&labels) {
        if label.apply(|i| &input[i], work)?.0 != element.value.0 {
            return Err(CommutativeAlgebraError::Invariant(
                "invalid labeled Gröbner basis",
            ));
        }
    }
    // For F = GB and G = FA, every v in ker(F) is the lift A(Bv)
    // plus a combination of the input defects (I - AB)e_i.
    let mut relations = Vec::new();
    for (index, value) in input.iter().enumerate() {
        let (remainder, quotient) =
            divide(value.copy_for_division(work)?, &elements, &order, work)?;
        require_zero(remainder)?;
        work.charge(order.variables.max(1))?;
        let mut defect = Vector::unit(order.variables, index);
        defect.subtract(quotient.apply(|k| &labels[k], work)?, work)?;
        if !defect.is_zero() {
            relations.push(defect);
        }
    }
    for relation in schreyer_relations(&elements, &order, work)? {
        let lift = relation.apply(|i| &labels[i], work)?;
        if !lift.is_zero() {
            relations.push(lift);
        }
    }
    for relation in &relations {
        require_zero(relation.apply(|i| &input[i], work)?)?;
    }
    Ok(relations)
}

impl<F: Field> SchreyerBasis<F> {
    pub(super) fn initial(
        input: &[Vector<F>],
        variables: usize,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let order = Order::base(variables);
        let basis = buchberger(input, &order, false, work)?;
        let mut elements = prune(basis.elements, work)?;
        autoreduce(&mut elements, &order, work)?;
        for value in input {
            let (remainder, _) = divide(value.copy_for_division(work)?, &elements, &order, work)?;
            require_zero(remainder)?;
        }
        Ok(Self { elements, order })
    }

    pub(super) fn len(&self) -> usize {
        self.elements.len()
    }

    pub(super) fn vectors(&self) -> impl Iterator<Item = &Vector<F>> {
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

fn try_lex_coprime_syzygies<F: Field>(
    input: &[Vector<F>],
    variables: usize,
    work: &mut Work,
) -> Result<Option<Vec<Vector<F>>>, CommutativeAlgebraError> {
    let mut nonzero: Vec<(usize, &Term)> = Vec::new();
    for (index, value) in input.iter().enumerate() {
        if let Some(lead) = value.0.keys().next_back() {
            nonzero.push((index, lead));
        }
    }
    for (b, &(_, right)) in nonzero.iter().enumerate() {
        symrs_core::check_cancelled()?;
        for &(_, left) in &nonzero[..b] {
            if !left.coprime(right) {
                return Ok(None);
            }
        }
    }
    let mut relations = Vec::new();
    for (index, value) in input.iter().enumerate() {
        if value.is_zero() {
            work.charge(variables.max(1))?;
            relations.push(Vector::unit(variables, index));
        }
    }
    for (b, &(j, _)) in nonzero.iter().enumerate() {
        for &(i, _) in &nonzero[..b] {
            work.pair()?;
            let relation = scalar_koszul(&input[i], i, &input[j], j, work)?;
            require_zero(relation.apply(|k| &input[k], work)?)?;
            relations.push(relation);
        }
    }
    Ok(Some(relations))
}

fn scalar_koszul<F: Field>(
    left: &Vector<F>,
    left_index: usize,
    right: &Vector<F>,
    right_index: usize,
    work: &mut Work,
) -> Result<Vector<F>, CommutativeAlgebraError> {
    let mut relation = Vector(BTreeMap::new());
    work.charge(left.0.len().saturating_add(right.0.len()))?;
    for (term, coefficient) in &right.0 {
        relation.add(
            Term {
                component: left_index,
                powers: term.powers.clone(),
            },
            coefficient.clone(),
            work,
        )?;
    }
    for (term, coefficient) in &left.0 {
        relation.add(
            Term {
                component: right_index,
                powers: term.powers.clone(),
            },
            -coefficient.clone(),
            work,
        )?;
    }
    Ok(relation)
}

fn buchberger<F: Field>(
    input: &[Vector<F>],
    order: &Order,
    track_labels: bool,
    work: &mut Work,
) -> Result<LabeledBasis<F>, CommutativeAlgebraError> {
    let mut basis = LabeledBasis {
        elements: Vec::new(),
        labels: Vec::new(),
        active: Vec::new(),
    };
    let mut pairs = Vec::new();
    for (index, value) in input.iter().enumerate() {
        let (remainder, quotient) = divide_active(
            value.copy_for_division(work)?,
            &basis.elements,
            &basis.active,
            order,
            work,
        )?;
        if !remainder.is_zero() {
            let label = if track_labels {
                work.charge(order.variables.max(1))?;
                let seed = Vector::unit(order.variables, index);
                Some(basis.lift_difference(seed, &quotient, work)?)
            } else {
                None
            };
            basis.adjoin(remainder, label, order, &mut pairs, work)?;
        }
    }
    while let Some(pair) = pop_next_pair(&mut pairs, order) {
        let Some(seed) = s_pair(&basis.elements, pair.left, pair.right, work)? else {
            continue;
        };
        let difference = seed.apply(|k| &basis.elements[k].value, work)?;
        let (remainder, quotient) =
            divide_active(difference, &basis.elements, &basis.active, order, work)?;
        if !remainder.is_zero() {
            let label = if track_labels {
                let seed = seed.apply(|k| &basis.labels[k], work)?;
                Some(basis.lift_difference(seed, &quotient, work)?)
            } else {
                None
            };
            basis.adjoin(remainder, label, order, &mut pairs, work)?;
        }
    }
    Ok(basis)
}

fn pop_next_pair(pairs: &mut Vec<CriticalPair>, order: &Order) -> Option<CriticalPair> {
    let best = pairs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            order
                .compare(&a.lcm, &b.lcm)
                .then_with(|| a.right.cmp(&b.right))
                .then_with(|| a.left.cmp(&b.left))
        })?
        .0;
    Some(pairs.swap_remove(best))
}

impl<F: Field> LabeledBasis<F> {
    fn lift_difference(
        &self,
        mut seed: Vector<F>,
        quotient: &Vector<F>,
        work: &mut Work,
    ) -> Result<Vector<F>, CommutativeAlgebraError> {
        seed.subtract(quotient.apply(|i| &self.labels[i], work)?, work)?;
        Ok(seed)
    }

    fn adjoin(
        &mut self,
        mut value: Vector<F>,
        label: Option<Vector<F>>,
        order: &Order,
        pairs: &mut Vec<CriticalPair>,
        work: &mut Work,
    ) -> Result<(), CommutativeAlgebraError> {
        let (lead, scale) = BasisElement::leading_scale(&value, order, work)?;
        value.scale(&scale, work)?;
        if let Some(mut label) = label {
            label.scale(&scale, work)?;
            self.labels.push(label);
        }
        let index = self.elements.len();
        self.elements.push(BasisElement { value, lead });
        self.active.push(true);
        self.update_pairs(index, pairs, work)
    }

    fn update_pairs(
        &mut self,
        index: usize,
        pairs: &mut Vec<CriticalPair>,
        work: &mut Work,
    ) -> Result<(), CommutativeAlgebraError> {
        let new_lead = &self.elements[index].lead;
        work.charge(index.saturating_add(pairs.len()))?;
        // Gebauer-Moeller chain criterion on existing pairs.
        pairs.retain(|pair| {
            if !new_lead.divides(&pair.lcm) {
                return true;
            }
            let left_lcm = self.elements[pair.left].lead.lcm(new_lead);
            let right_lcm = self.elements[pair.right].lead.lcm(new_lead);
            left_lcm == pair.lcm || right_lcm == pair.lcm
        });
        // Gebauer-Moeller B_new filter + Buchberger's first (coprime) criterion.
        let candidates: Vec<(usize, Term)> = (0..index)
            .filter(|&i| self.active[i] && self.elements[i].lead.component == new_lead.component)
            .map(|i| (i, self.elements[i].lead.lcm(new_lead)))
            .collect();
        for &(i, ref lcm_i) in &candidates {
            symrs_core::check_cancelled()?;
            let dominated = candidates
                .iter()
                .any(|&(k, ref lcm_k)| k != i && lcm_k.divides(lcm_i) && (lcm_k != lcm_i || k < i));
            if !dominated && !self.elements[i].lead.coprime(new_lead) {
                pairs.push(CriticalPair {
                    left: i,
                    right: index,
                    lcm: lcm_i.clone(),
                });
            }
        }
        for k in 0..index {
            if self.active[k] && new_lead.divides(&self.elements[k].lead) {
                self.active[k] = false;
            }
        }
        Ok(())
    }
}

fn schreyer_relations<F: Field>(
    elements: &[BasisElement<F>],
    order: &Order,
    work: &mut Work,
) -> Result<Vec<Vector<F>>, CommutativeAlgebraError> {
    let mut relations = Vec::new();
    let scalar_module = order.is_base();
    // With later-position ties, (i,j) leads in j. Ordering by j then i gives
    // recursively strictly decreasing index tuples along the Schreyer construction.
    for j in 1..elements.len() {
        work.charge(j)?;
        let right = &elements[j].lead;
        let candidates: Vec<(usize, Vec<u32>)> = (0..j)
            .filter(|&i| elements[i].lead.component == right.component)
            .map(|i| (i, multiplier_powers(right, &elements[i].lead)))
            .collect();
        for &(i, ref mult_i) in &candidates {
            symrs_core::check_cancelled()?;
            // Schreyer's criterion: discard pairs whose leading term m_{ji} e_j
            // is already divisible by another minimal pair m_{jk} e_j for k < j.
            let dominated = candidates.iter().any(|&(k, ref mult_k)| {
                k != i && powers_divide(mult_k, mult_i) && (mult_k != mult_i || k < i)
            });
            if dominated {
                continue;
            }
            if scalar_module && elements[i].lead.coprime(right) {
                work.pair()?;
                relations.push(scalar_koszul(
                    &elements[i].value,
                    i,
                    &elements[j].value,
                    j,
                    work,
                )?);
                continue;
            }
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

fn multiplier_powers(base: &Term, target: &Term) -> Vec<u32> {
    base.powers
        .iter()
        .zip(&target.powers)
        .map(|(&a, &b)| b.saturating_sub(a))
        .collect()
}

fn powers_divide(left: &[u32], right: &[u32]) -> bool {
    left.iter().zip(right).all(|(a, b)| a <= b)
}

fn s_pair<F: Field>(
    basis: &[BasisElement<F>],
    i: usize,
    j: usize,
    work: &mut Work,
) -> Result<Option<Vector<F>>, CommutativeAlgebraError> {
    let left = &basis[i].lead;
    let right = &basis[j].lead;
    if left.component != right.component {
        return Ok(None);
    }
    work.pair()?;
    work.charge(left.powers.len().max(1).saturating_mul(2))?;
    Ok(Some(Vector(BTreeMap::from([
        (
            Term {
                component: i,
                powers: multiplier_powers(left, right),
            },
            F::one(),
        ),
        (
            Term {
                component: j,
                powers: multiplier_powers(right, left),
            },
            -F::one(),
        ),
    ]))))
}

fn divide<F: Field>(
    dividend: Vector<F>,
    basis: &[BasisElement<F>],
    order: &Order,
    work: &mut Work,
) -> Result<(Vector<F>, Vector<F>), CommutativeAlgebraError> {
    divide_with_filter(dividend, basis, None, order, work)
}

fn divide_active<F: Field>(
    dividend: Vector<F>,
    basis: &[BasisElement<F>],
    active: &[bool],
    order: &Order,
    work: &mut Work,
) -> Result<(Vector<F>, Vector<F>), CommutativeAlgebraError> {
    divide_with_filter(dividend, basis, Some(active), order, work)
}

fn divide_with_filter<F: Field>(
    mut dividend: Vector<F>,
    basis: &[BasisElement<F>],
    active: Option<&[bool]>,
    order: &Order,
    work: &mut Work,
) -> Result<(Vector<F>, Vector<F>), CommutativeAlgebraError> {
    let mut remainder = Vector(BTreeMap::new());
    let mut quotient = Vector(BTreeMap::new());
    while let Some((lead, coefficient)) = dividend.leading(order, work)? {
        work.charge(basis.len().saturating_mul(order.variables.max(1)))?;
        if let Some((index, divisor)) = basis
            .iter()
            .enumerate()
            .filter(|&(index, g)| active.is_none_or(|mask| mask[index]) && g.lead.divides(lead))
            .min_by_key(|&(index, g)| (g.value.0.len(), index))
        {
            let powers: Vec<_> = lead
                .powers
                .iter()
                .zip(&divisor.lead.powers)
                .map(|(a, b)| a - b)
                .collect();
            let negative = -coefficient.clone();
            dividend.add_multiple(&divisor.value, &powers, &negative, work)?;
            quotient.add(
                Term {
                    component: index,
                    powers,
                },
                -negative,
                work,
            )?;
        } else {
            let lead = lead.clone();
            let coefficient = dividend.0.remove(&lead).expect("leading term is present");
            remainder.add(lead, coefficient, work)?;
        }
    }
    Ok((remainder, quotient))
}

fn autoreduce<F: Field>(
    elements: &mut [BasisElement<F>],
    order: &Order,
    work: &mut Work,
) -> Result<(), CommutativeAlgebraError> {
    for index in 0..elements.len() {
        let lead = elements[index].lead.clone();
        let mut tail = elements[index].value.copy_for_division(work)?;
        tail.0.remove(&lead);
        let (mut reduced, _) = divide(tail, elements, order, work)?;
        reduced.0.insert(lead, F::one());
        elements[index].value = reduced;
    }
    Ok(())
}

fn require_zero<F: Field>(value: Vector<F>) -> Result<(), CommutativeAlgebraError> {
    if !value.is_zero() {
        return Err(CommutativeAlgebraError::Invariant(
            "Schreyer relation does not reduce to zero",
        ));
    }
    Ok(())
}

fn prune_mask<F: Field>(
    elements: &[BasisElement<F>],
    work: &mut Work,
) -> Result<Vec<bool>, CommutativeAlgebraError> {
    work.charge(elements.len().saturating_mul(elements.len()))?;
    Ok(elements
        .iter()
        .enumerate()
        .map(|(i, a)| {
            !elements
                .iter()
                .enumerate()
                .any(|(j, b)| i != j && b.lead.divides(&a.lead) && (b.lead != a.lead || j < i))
        })
        .collect())
}

fn prune<F: Field>(
    elements: Vec<BasisElement<F>>,
    work: &mut Work,
) -> Result<Vec<BasisElement<F>>, CommutativeAlgebraError> {
    let keep = prune_mask(&elements, work)?;
    Ok(elements
        .into_iter()
        .zip(keep)
        .filter_map(|(element, keep)| keep.then_some(element))
        .collect())
}

struct PrunedBasis<F: Field> {
    elements: Vec<BasisElement<F>>,
    labels: Vec<Vector<F>>,
}

fn prune_labeled<F: Field>(
    elements: Vec<BasisElement<F>>,
    labels: Vec<Vector<F>>,
    work: &mut Work,
) -> Result<PrunedBasis<F>, CommutativeAlgebraError> {
    let keep = prune_mask(&elements, work)?;
    let mut kept_elements = Vec::new();
    let mut kept_labels = Vec::new();
    for ((element, label), keep) in elements.into_iter().zip(labels).zip(keep) {
        if keep {
            kept_elements.push(element);
            kept_labels.push(label);
        }
    }
    Ok(PrunedBasis {
        elements: kept_elements,
        labels: kept_labels,
    })
}

impl<F: Field> BasisElement<F> {
    fn monic(
        mut value: Vector<F>,
        order: &Order,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let (lead, scale) = Self::leading_scale(&value, order, work)?;
        value.scale(&scale, work)?;
        Ok(Self { value, lead })
    }

    fn leading_scale(
        value: &Vector<F>,
        order: &Order,
        work: &mut Work,
    ) -> Result<(Term, F::Element), CommutativeAlgebraError> {
        let (lead, coefficient) =
            value
                .leading(order, work)?
                .ok_or(CommutativeAlgebraError::Invariant(
                    "zero Gröbner basis element",
                ))?;
        Ok((lead.clone(), F::quotient(&F::one(), coefficient, work)?))
    }
}

impl Vector<RationalFunctionField> {
    pub(super) fn function_field(
        terms: &[(PackedMonomial, RationalFunction)],
        permutation: &[usize],
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        work.charge(1usize.saturating_add(terms.len().saturating_mul(permutation.len().max(1))))?;
        let mut values = BTreeMap::new();
        for (monomial, coefficient) in terms {
            RationalFunctionField::check(coefficient, work)?;
            let powers = permutation.iter().map(|&i| monomial.exponent(i)).collect();
            values.insert(
                Term {
                    component: 0,
                    powers,
                },
                coefficient.clone(),
            );
        }
        Ok(Self(values))
    }
}

impl Vector<RationalField> {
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
}

impl<F: Field> Vector<F> {
    pub(super) fn terms(&self) -> impl Iterator<Item = (usize, &[u32], &F::Element)> {
        self.0
            .iter()
            .map(|(term, c)| (term.component, term.powers.as_slice(), c))
    }

    fn copy_for_division(&self, work: &mut Work) -> Result<Self, CommutativeAlgebraError> {
        work.charge(self.0.len())?;
        for coefficient in self.0.values() {
            F::check(coefficient, work)?;
        }
        Ok(Self(self.0.clone()))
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
            F::one(),
        )]))
    }

    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn leading(
        &self,
        order: &Order,
        work: &mut Work,
    ) -> Result<Option<(&Term, &F::Element)>, CommutativeAlgebraError> {
        work.charge(self.0.len().saturating_mul(order.variables.max(1)))?;
        Ok(self.0.iter().max_by(|(a, _), (b, _)| order.compare(a, b)))
    }

    fn apply<'a>(
        &self,
        columns: impl Fn(usize) -> &'a Self,
        work: &mut Work,
    ) -> Result<Self, CommutativeAlgebraError> {
        let mut result = Self(BTreeMap::new());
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
        coefficient: &F::Element,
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
                F::product(coefficient, factor, work)?,
                work,
            )?;
        }
        Ok(())
    }

    fn subtract(&mut self, other: Self, work: &mut Work) -> Result<(), CommutativeAlgebraError> {
        work.charge(other.0.len())?;
        for (term, coefficient) in other.0 {
            self.add(term, -coefficient, work)?;
        }
        Ok(())
    }

    fn scale(
        &mut self,
        factor: &F::Element,
        work: &mut Work,
    ) -> Result<(), CommutativeAlgebraError> {
        if !F::is_one(factor) {
            work.charge(self.0.len())?;
            for coefficient in self.0.values_mut() {
                *coefficient = F::product(coefficient, factor, work)?;
                F::check(coefficient, work)?;
            }
        }
        Ok(())
    }

    fn add(
        &mut self,
        term: Term,
        coefficient: F::Element,
        work: &mut Work,
    ) -> Result<(), CommutativeAlgebraError> {
        if F::is_zero(&coefficient) {
            return Ok(());
        }
        match self.0.entry(term) {
            Entry::Vacant(slot) => {
                F::check(&coefficient, work)?;
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                F::accumulate(slot.get_mut(), coefficient, work)?;
                if F::is_zero(slot.get()) {
                    slot.remove();
                }
            }
        }
        Ok(())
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

    fn coprime(&self, other: &Self) -> bool {
        self.component == other.component
            && self
                .powers
                .iter()
                .zip(&other.powers)
                .all(|(&a, &b)| a == 0 || b == 0)
    }

    fn lcm(&self, other: &Self) -> Self {
        debug_assert_eq!(self.component, other.component);
        Self {
            component: self.component,
            powers: self
                .powers
                .iter()
                .zip(&other.powers)
                .map(|(&a, &b)| a.max(b))
                .collect(),
        }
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

    fn is_base(&self) -> bool {
        self.signatures.len() == 1 && self.signatures[0].positions.is_empty()
    }

    fn induced<F: Field>(
        &self,
        basis: &[BasisElement<F>],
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
