//! Sparse rational elements and graded connected Hopf operations.

use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::WorkGuard;

use super::{HopfError, HopfLimits, Result};

/// A basis of a nonnegatively graded algebra. The unit is the only basis element of degree zero.
pub trait GradedBasis: Clone + Ord {
    fn degree(&self) -> usize;
}

/// An exact sparse linear combination. Coefficients equal to zero are never stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HopfElement<B> {
    terms: BTreeMap<B, BigRational>,
}

pub type TensorElement<B> = HopfElement<(B, B)>;

impl<B: Ord> HopfElement<B> {
    pub const fn new() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    pub fn basis(basis: B) -> Self {
        Self::from_iter([(basis, BigRational::one())])
    }

    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&B, &BigRational)> {
        self.terms.iter()
    }

    pub fn coefficient(&self, basis: &B) -> BigRational {
        self.terms.get(basis).cloned().unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn add_term(&mut self, basis: B, coefficient: BigRational) {
        if coefficient.is_zero() {
            return;
        }
        match self.terms.entry(basis) {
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

impl<B: Ord> Default for HopfElement<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Ord> FromIterator<(B, BigRational)> for HopfElement<B> {
    fn from_iter<I: IntoIterator<Item = (B, BigRational)>>(terms: I) -> Self {
        let mut result = Self::new();
        for (basis, coefficient) in terms {
            result.add_term(basis, coefficient);
        }
        result
    }
}

/// Shared operation budget for basis implementations and recursive algorithms.
#[derive(Debug)]
pub struct HopfBudget {
    limits: HopfLimits,
    steps: WorkGuard,
}

impl HopfBudget {
    pub const fn new(limits: HopfLimits) -> Self {
        Self {
            steps: WorkGuard::with_limit(Some(limits.max_steps)),
            limits,
        }
    }

    pub fn check_degree(&self, degree: usize) -> Result<()> {
        if degree > self.limits.max_degree {
            return Err(HopfError::LimitExceeded("degree"));
        }
        Ok(())
    }

    pub fn check_terms(&self, terms: usize) -> Result<()> {
        if terms > self.limits.max_terms {
            return Err(HopfError::LimitExceeded("terms"));
        }
        Ok(())
    }

    pub fn step(&mut self) -> Result<()> {
        self.spend(1)
    }

    pub fn spend(&mut self, steps: usize) -> Result<()> {
        self.steps
            .charge(steps)
            .map_err(|error| error.into_error(|_| HopfError::LimitExceeded("steps")))
    }
}

/// A rational Hopf algebra with a homogeneous basis and a one-dimensional degree-zero part.
/// Implement the basis product and only the positive-degree part of the coproduct.
pub trait GradedConnectedHopf {
    type Basis: GradedBasis;

    fn unit(&self) -> Self::Basis;

    fn multiply_basis(
        &self,
        left: &Self::Basis,
        right: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Self::Basis>>;

    fn reduced_coproduct_basis(
        &self,
        basis: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Self::Basis>>;

    fn counit(&self, value: &HopfElement<Self::Basis>) -> BigRational {
        value.coefficient(&self.unit())
    }

    fn multiply(
        &self,
        left: &HopfElement<Self::Basis>,
        right: &HopfElement<Self::Basis>,
        limits: HopfLimits,
    ) -> Result<HopfElement<Self::Basis>> {
        multiply_with_budget(self, left, right, &mut HopfBudget::new(limits))
    }

    fn coproduct(
        &self,
        value: &HopfElement<Self::Basis>,
        limits: HopfLimits,
    ) -> Result<TensorElement<Self::Basis>> {
        coproduct_with_budget(self, value, &mut HopfBudget::new(limits))
    }

    fn coproduct_basis(
        &self,
        basis: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Self::Basis>> {
        let mut reduced = checked_reduced(self, basis, budget)?;
        let unit = self.unit();
        reduced.add_term((basis.clone(), unit.clone()), BigRational::one());
        if basis != &unit {
            reduced.add_term((unit, basis.clone()), BigRational::one());
        }
        budget.check_terms(reduced.len())?;
        Ok(reduced)
    }

    fn antipode(
        &self,
        value: &HopfElement<Self::Basis>,
        limits: HopfLimits,
    ) -> Result<HopfElement<Self::Basis>> {
        let mut budget = HopfBudget::new(limits);
        budget.check_terms(value.len())?;
        let mut memo = BTreeMap::new();
        let mut result = HopfElement::new();
        for (basis, coefficient) in value.terms() {
            let image = recursive_antipode(self, basis, &mut memo, &mut budget)?;
            add_scaled(&mut result, &image, coefficient, &mut budget)?;
        }
        Ok(result)
    }

    fn antipode_on_basis(
        &self,
        basis: &Self::Basis,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Self::Basis>> {
        recursive_antipode(self, basis, &mut BTreeMap::new(), budget)
    }

    /// Convolution of two linear endomorphisms specified on basis elements.
    fn convolution<F, G>(
        &self,
        left: F,
        right: G,
        value: &HopfElement<Self::Basis>,
        limits: HopfLimits,
    ) -> Result<HopfElement<Self::Basis>>
    where
        F: FnMut(&Self::Basis, &mut HopfBudget) -> Result<HopfElement<Self::Basis>>,
        G: FnMut(&Self::Basis, &mut HopfBudget) -> Result<HopfElement<Self::Basis>>,
    {
        let mut budget = HopfBudget::new(limits);
        let delta = coproduct_with_budget(self, value, &mut budget)?;
        convolve(self, left, right, &delta, &mut budget)
    }

    fn verify_coassociativity(&self, basis: &Self::Basis, limits: HopfLimits) -> Result<bool> {
        let mut budget = HopfBudget::new(limits);
        let delta = self.coproduct_basis(basis, &mut budget)?;
        let mut lhs = HopfElement::new();
        let mut rhs = HopfElement::new();
        for ((a, b), coefficient) in delta.terms() {
            for ((x, y), c) in self.coproduct_basis(a, &mut budget)?.terms() {
                insert(
                    &mut lhs,
                    (x.clone(), y.clone(), b.clone()),
                    coefficient * c,
                    &mut budget,
                )?;
            }
            for ((y, z), c) in self.coproduct_basis(b, &mut budget)?.terms() {
                insert(
                    &mut rhs,
                    (a.clone(), y.clone(), z.clone()),
                    coefficient * c,
                    &mut budget,
                )?;
            }
        }
        Ok(lhs == rhs)
    }

    /// Check both convolution inverse identities against the counit followed by the unit.
    fn verify_antipode_axiom(&self, basis: &Self::Basis, limits: HopfLimits) -> Result<bool> {
        let mut budget = HopfBudget::new(limits);
        let delta = self.coproduct_basis(basis, &mut budget)?;
        let mut memo = BTreeMap::new();
        let mut antipode = |key: &Self::Basis, budget: &mut HopfBudget| {
            recursive_antipode(self, key, &mut memo, budget)
        };
        let id = |key: &Self::Basis, _: &mut HopfBudget| Ok(HopfElement::basis(key.clone()));
        let expected = if basis == &self.unit() {
            HopfElement::basis(self.unit())
        } else {
            HopfElement::new()
        };
        Ok(
            convolve(self, &mut antipode, id, &delta, &mut budget)? == expected
                && convolve(self, id, antipode, &delta, &mut budget)? == expected,
        )
    }

    fn verify_bialgebra_homomorphism(
        &self,
        left: &Self::Basis,
        right: &Self::Basis,
        limits: HopfLimits,
    ) -> Result<bool> {
        let mut budget = HopfBudget::new(limits);
        let product = checked_product(self, left, right, &mut budget)?;
        let lhs = coproduct_with_budget(self, &product, &mut budget)?;
        let left_delta = self.coproduct_basis(left, &mut budget)?;
        let right_delta = self.coproduct_basis(right, &mut budget)?;
        let mut rhs = TensorElement::new();
        for ((a, b), x) in left_delta.terms() {
            for ((c, d), y) in right_delta.terms() {
                let ac = checked_product(self, a, c, &mut budget)?;
                let bd = checked_product(self, b, d, &mut budget)?;
                let weight = x * y;
                for (u, u_weight) in ac.terms() {
                    for (v, v_weight) in bd.terms() {
                        insert(
                            &mut rhs,
                            (u.clone(), v.clone()),
                            &weight * u_weight * v_weight,
                            &mut budget,
                        )?;
                    }
                }
            }
        }
        Ok(lhs == rhs)
    }
}

fn coproduct_with_budget<H: GradedConnectedHopf + ?Sized>(
    algebra: &H,
    value: &HopfElement<H::Basis>,
    budget: &mut HopfBudget,
) -> Result<TensorElement<H::Basis>> {
    budget.check_terms(value.len())?;
    let mut result = TensorElement::new();
    for (basis, weight) in value.terms() {
        add_scaled(
            &mut result,
            &algebra.coproduct_basis(basis, budget)?,
            weight,
            budget,
        )?;
    }
    Ok(result)
}

fn multiply_with_budget<H: GradedConnectedHopf + ?Sized>(
    algebra: &H,
    left: &HopfElement<H::Basis>,
    right: &HopfElement<H::Basis>,
    budget: &mut HopfBudget,
) -> Result<HopfElement<H::Basis>> {
    budget.check_terms(left.len().max(right.len()))?;
    let mut result = HopfElement::new();
    for (a, x) in left.terms() {
        for (b, y) in right.terms() {
            add_scaled(
                &mut result,
                &checked_product(algebra, a, b, budget)?,
                &(x * y),
                budget,
            )?;
        }
    }
    Ok(result)
}

fn checked_product<H: GradedConnectedHopf + ?Sized>(
    algebra: &H,
    a: &H::Basis,
    b: &H::Basis,
    budget: &mut HopfBudget,
) -> Result<HopfElement<H::Basis>> {
    budget.step()?;
    let degree = a
        .degree()
        .checked_add(b.degree())
        .ok_or(HopfError::LimitExceeded("degree"))?;
    budget.check_degree(degree)?;
    let product = algebra.multiply_basis(a, b, budget)?;
    budget.check_terms(product.len())?;
    budget.spend(product.len())?;
    if product.terms().any(|(term, _)| term.degree() != degree) {
        return Err(HopfError::Invalid("inhomogeneous basis product"));
    }
    Ok(product)
}

pub(super) fn checked_reduced<H: GradedConnectedHopf + ?Sized>(
    algebra: &H,
    basis: &H::Basis,
    budget: &mut HopfBudget,
) -> Result<TensorElement<H::Basis>> {
    budget.step()?;
    let degree = basis.degree();
    budget.check_degree(degree)?;
    let unit = algebra.unit();
    if unit.degree() != 0 || (degree == 0 && basis != &unit) {
        return Err(HopfError::Invalid(
            "the unit must be the sole degree-zero basis element",
        ));
    }
    let reduced = algebra.reduced_coproduct_basis(basis, budget)?;
    budget.check_terms(reduced.len())?;
    budget.spend(reduced.len())?;
    if reduced.terms().any(|((a, b), _)| {
        let (x, y) = (a.degree(), b.degree());
        x == 0 || y == 0 || x.checked_add(y) != Some(degree)
    }) {
        return Err(HopfError::Invalid(
            "reduced coproduct must split degree into positive parts",
        ));
    }
    Ok(reduced)
}

fn recursive_antipode<H: GradedConnectedHopf + ?Sized>(
    algebra: &H,
    basis: &H::Basis,
    memo: &mut BTreeMap<H::Basis, HopfElement<H::Basis>>,
    budget: &mut HopfBudget,
) -> Result<HopfElement<H::Basis>> {
    budget.step()?;
    if let Some(value) = memo.get(basis) {
        budget.spend(value.len())?;
        return Ok(value.clone());
    }
    let delta = checked_reduced(algebra, basis, budget)?;
    let mut result = HopfElement::new();
    let sign = if basis == &algebra.unit() { 1 } else { -1 };
    insert(
        &mut result,
        basis.clone(),
        BigRational::from_integer(sign.into()),
        budget,
    )?;
    for ((a, b), weight) in delta.terms() {
        for (term, coefficient) in recursive_antipode(algebra, a, memo, budget)?.terms() {
            let product = checked_product(algebra, term, b, budget)?;
            add_scaled(&mut result, &product, &(-weight * coefficient), budget)?;
        }
    }
    budget.check_terms(memo.len() + 1)?;
    budget.spend(result.len())?;
    memo.insert(basis.clone(), result.clone());
    Ok(result)
}

fn convolve<H, F, G>(
    algebra: &H,
    mut left: F,
    mut right: G,
    delta: &TensorElement<H::Basis>,
    budget: &mut HopfBudget,
) -> Result<HopfElement<H::Basis>>
where
    H: GradedConnectedHopf + ?Sized,
    F: FnMut(&H::Basis, &mut HopfBudget) -> Result<HopfElement<H::Basis>>,
    G: FnMut(&H::Basis, &mut HopfBudget) -> Result<HopfElement<H::Basis>>,
{
    let mut result = HopfElement::new();
    for ((a, b), coefficient) in delta.terms() {
        budget.step()?;
        let product = multiply_with_budget(algebra, &left(a, budget)?, &right(b, budget)?, budget)?;
        add_scaled(&mut result, &product, coefficient, budget)?;
    }
    Ok(result)
}

fn add_scaled<B: Clone + Ord>(
    result: &mut HopfElement<B>,
    value: &HopfElement<B>,
    scale: &BigRational,
    budget: &mut HopfBudget,
) -> Result<()> {
    for (basis, coefficient) in value.terms() {
        insert(result, basis.clone(), coefficient * scale, budget)?;
    }
    Ok(())
}

fn insert<B: Ord>(
    result: &mut HopfElement<B>,
    basis: B,
    weight: BigRational,
    budget: &mut HopfBudget,
) -> Result<()> {
    budget.step()?;
    result.add_term(basis, weight);
    budget.check_terms(result.len())
}
