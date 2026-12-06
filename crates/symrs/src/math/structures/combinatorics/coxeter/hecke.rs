use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::UniPolynomial;

use super::{CoxeterElement, CoxeterError, CoxeterGroup, RootSign};

/// An exact sparse element of `ℤ[v, v⁻¹]`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LaurentPolynomial(BTreeMap<BigInt, BigInt>);

/// A sparse linear combination of standard basis elements `T_w`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeckeElement {
    system: CoxeterElement,
    terms: BTreeMap<CoxeterElement, LaurentPolynomial>,
}

/// The equal-parameter algebra with `(T_s - v)(T_s + v⁻¹) = 0`.
#[derive(Clone, Debug)]
pub struct HeckeAlgebra<'a> {
    group: &'a CoxeterGroup,
    delta: LaurentPolynomial,
    negative_delta: LaurentPolynomial,
}

/// A reusable cache of Kazhdan–Lusztig `C'` basis expansions.
#[derive(Debug)]
pub struct KazhdanLusztig<'a> {
    algebra: HeckeAlgebra<'a>,
    basis: CanonicalCache,
}

type CanonicalCache = BTreeMap<CoxeterElement, HeckeElement>;

impl<'a> HeckeAlgebra<'a> {
    pub fn new(group: &'a CoxeterGroup) -> Self {
        let delta =
            LaurentPolynomial::from_terms([(1.into(), 1.into()), ((-1).into(), (-1).into())]);
        let negative_delta = delta.bar();
        Self {
            group,
            delta,
            negative_delta,
        }
    }

    pub fn zero(&self) -> HeckeElement {
        HeckeElement {
            system: self.group.identity(),
            terms: BTreeMap::new(),
        }
    }

    pub fn one(&self) -> HeckeElement {
        self.basis_same_system(self.group.identity())
    }

    pub fn basis(&self, w: &CoxeterElement) -> Result<HeckeElement, CoxeterError> {
        self.group.check_element(w)?;
        Ok(self.basis_same_system(w.clone()))
    }

    /// Construct a standard-basis expansion, merging duplicate terms.
    pub fn element(
        &self,
        terms: impl IntoIterator<Item = (CoxeterElement, LaurentPolynomial)>,
    ) -> Result<HeckeElement, CoxeterError> {
        let mut result = self.zero();
        let unit = LaurentPolynomial::monomial(0, 1);
        for (w, coefficient) in terms {
            self.group.check_element(&w)?;
            result.accumulate(w, &coefficient, &unit, self.group)?;
        }
        Ok(result)
    }

    pub fn multiply(
        &self,
        left: &HeckeElement,
        right: &HeckeElement,
    ) -> Result<HeckeElement, CoxeterError> {
        self.check_element(left)?;
        self.check_element(right)?;
        let mut result = self.zero();
        for (word, coefficient) in right.terms() {
            let product = word
                .reduced_word()
                .iter()
                .try_fold(left.clone(), |accumulated, &s| {
                    self.through_generator(&accumulated, s, false)
                })?;
            result.add_scaled(&product, coefficient, self.group)?;
        }
        Ok(result)
    }

    /// The semilinear algebra involution `v ↦ v⁻¹`, `T_w ↦ (T_{w⁻¹})⁻¹`.
    pub fn bar(&self, value: &HeckeElement) -> Result<HeckeElement, CoxeterError> {
        self.check_element(value)?;
        let mut result = self.zero();
        for (word, coefficient) in value.terms() {
            result.add_scaled(&self.bar_basis(word)?, &coefficient.bar(), self.group)?;
        }
        Ok(result)
    }

    /// Extract `R_{x,w}(q)` from the bar of `T_w`, with `q = v²`.
    pub fn r_polynomial(
        &self,
        x: &CoxeterElement,
        w: &CoxeterElement,
    ) -> Result<UniPolynomial, CoxeterError> {
        if !self.group.bruhat_leq(x, w)? {
            return Ok(UniPolynomial::zero());
        }
        let difference = w.length() - x.length();
        Ok(self
            .bar_basis(w)?
            .q_coefficient(x, difference, difference % 2 == 1))
    }

    fn check_element(&self, element: &HeckeElement) -> Result<(), CoxeterError> {
        self.group.check_element(&element.system)
    }

    fn basis_same_system(&self, w: CoxeterElement) -> HeckeElement {
        HeckeElement {
            system: self.group.identity(),
            terms: BTreeMap::from([(w, LaurentPolynomial::monomial(0, 1))]),
        }
    }

    fn bar_basis(&self, w: &CoxeterElement) -> Result<HeckeElement, CoxeterError> {
        w.reduced_word().iter().try_fold(self.one(), |value, &s| {
            self.through_generator(&value, s, true)
        })
    }

    fn through_generator(
        &self,
        element: &HeckeElement,
        s: usize,
        inverse: bool,
    ) -> Result<HeckeElement, CoxeterError> {
        let mut result = self.zero();
        let unit = LaurentPolynomial::monomial(0, 1);
        for (w, coefficient) in element.terms() {
            let (ws, sign) = self.group.right_step(w, s);
            result.accumulate(ws, coefficient, &unit, self.group)?;
            match (sign, inverse) {
                (RootSign::Negative, false) => {
                    result.accumulate(w.clone(), coefficient, &self.delta, self.group)?
                }
                (RootSign::Positive, true) => {
                    result.accumulate(w.clone(), coefficient, &self.negative_delta, self.group)?
                }
                _ => {}
            }
        }
        Ok(result)
    }

    fn canonical_basis<'cache>(
        &self,
        cache: &'cache mut CanonicalCache,
        w: &CoxeterElement,
    ) -> Result<&'cache HeckeElement, CoxeterError> {
        self.group.check_element(w)?;
        self.ensure_basis(cache, w)?;
        Ok(&cache[w])
    }

    fn kl_polynomial(
        &self,
        cache: &mut CanonicalCache,
        x: &CoxeterElement,
        w: &CoxeterElement,
    ) -> Result<UniPolynomial, CoxeterError> {
        if !self.group.bruhat_leq(x, w)? {
            return Ok(UniPolynomial::zero());
        }
        Ok(self
            .canonical_basis(cache, w)?
            .q_coefficient(x, w.length() - x.length(), false))
    }

    fn ensure_basis(
        &self,
        cache: &mut CanonicalCache,
        w: &CoxeterElement,
    ) -> Result<(), CoxeterError> {
        if cache.contains_key(w) {
            return Ok(());
        }
        // Each successively stripped prefix requires its own cache entry.
        self.group.check_expansion_insertion(w.length())?;
        let mut pending = vec![w.clone()];
        while let Some(w) = pending.last() {
            let s = *w.reduced_word().last().expect("identity is already cached");
            let shorter = self.group.right_step(w, s).0;
            let Some(previous) = cache.get(&shorter) else {
                pending.push(shorter);
                continue;
            };

            let corrections: Vec<_> = previous
                .terms()
                .filter_map(|(z, coefficient)| {
                    // The leading T_{ws} coefficient is 1, so it has no µ term.
                    let mu = coefficient.coefficient(-1);
                    (!mu.is_zero() && self.group.root_sign_same_system(z, s) == RootSign::Negative)
                        .then_some((z, mu))
                })
                .collect();
            if let Some((missing, _)) = corrections.iter().find(|(z, _)| !cache.contains_key(*z)) {
                pending.push((*missing).clone());
                continue;
            }

            self.group.check_expansion_insertion(cache.len())?;
            // C'_w = C'_{ws} C'_s minus µ(z,ws) C'_z over z < ws with zs < z.
            let mut product = self.through_generator(previous, s, false)?;
            product.add_scaled(previous, &LaurentPolynomial::monomial(-1, 1), self.group)?;
            for (z, mu) in corrections {
                product.add_scaled(&cache[z], &LaurentPolynomial::monomial(0, -mu), self.group)?;
            }
            cache.insert(pending.pop().expect("active dependency"), product);
        }
        Ok(())
    }
}

impl<'a> KazhdanLusztig<'a> {
    pub fn new(group: &'a CoxeterGroup) -> Self {
        let algebra = HeckeAlgebra::new(group);
        let basis = BTreeMap::from([(group.identity(), algebra.one())]);
        Self { algebra, basis }
    }

    /// The bar-invariant basis element `C'_w`, with leading term `T_w`.
    pub fn canonical_basis(&mut self, w: &CoxeterElement) -> Result<&HeckeElement, CoxeterError> {
        self.algebra.canonical_basis(&mut self.basis, w)
    }

    /// The ordinary Kazhdan–Lusztig polynomial `P_{x,w}(q)`, with `q = v²`.
    /// A pair outside the Bruhat order has polynomial zero.
    pub fn polynomial(
        &mut self,
        x: &CoxeterElement,
        w: &CoxeterElement,
    ) -> Result<UniPolynomial, CoxeterError> {
        self.algebra.kl_polynomial(&mut self.basis, x, w)
    }
}

impl HeckeElement {
    /// Nonzero standard-basis coefficients.
    pub fn terms(&self) -> impl Iterator<Item = (&CoxeterElement, &LaurentPolynomial)> {
        self.terms.iter()
    }

    pub fn coefficient(&self, w: &CoxeterElement) -> Option<&LaurentPolynomial> {
        self.terms.get(w)
    }

    fn add_scaled(
        &mut self,
        value: &Self,
        factor: &LaurentPolynomial,
        group: &CoxeterGroup,
    ) -> Result<(), CoxeterError> {
        for (w, coefficient) in value.terms() {
            self.accumulate(w.clone(), coefficient, factor, group)?;
        }
        Ok(())
    }

    fn accumulate(
        &mut self,
        w: CoxeterElement,
        coefficient: &LaurentPolynomial,
        factor: &LaurentPolynomial,
        group: &CoxeterGroup,
    ) -> Result<(), CoxeterError> {
        let count = self.terms.len();
        match self.terms.entry(w) {
            Entry::Vacant(slot) => {
                let product = coefficient.multiply(factor);
                if !product.is_zero() {
                    group.check_expansion_insertion(count)?;
                    slot.insert(product);
                }
            }
            Entry::Occupied(mut slot) => {
                slot.get_mut().add_product(coefficient, factor);
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
        Ok(())
    }

    fn q_coefficient(&self, w: &CoxeterElement, difference: usize, negate: bool) -> UniPolynomial {
        let Some(coefficient) = self.coefficient(w) else {
            return UniPolynomial::zero();
        };
        let shift = BigInt::from(difference);
        coefficient
            .terms()
            .map(|(power, value)| {
                let shifted = (power + &shift)
                    .to_usize()
                    .expect("normalized exponent must fit in the word length");
                assert!(
                    shifted.is_multiple_of(2),
                    "normalized exponent must have even parity"
                );
                UniPolynomial::monomial(
                    shifted / 2,
                    BigRational::from_integer(if negate { -value } else { value.clone() }),
                )
            })
            .sum()
    }
}

impl LaurentPolynomial {
    pub fn monomial(exponent: impl Into<BigInt>, coefficient: impl Into<BigInt>) -> Self {
        Self::from_terms([(exponent.into(), coefficient.into())])
    }

    /// Construct a Laurent polynomial from `(exponent, coefficient)` pairs.
    pub fn from_terms(terms: impl IntoIterator<Item = (BigInt, BigInt)>) -> Self {
        let mut polynomial = Self::default();
        for (exponent, coefficient) in terms {
            polynomial.accumulate(exponent, coefficient);
        }
        polynomial
    }

    pub fn terms(&self) -> impl Iterator<Item = (&BigInt, &BigInt)> {
        self.0.iter()
    }

    pub fn coefficient(&self, exponent: impl Into<BigInt>) -> BigInt {
        self.0.get(&exponent.into()).cloned().unwrap_or_default()
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub fn bar(&self) -> Self {
        Self::from_terms(self.terms().map(|(p, c)| (-p, c.clone())))
    }

    pub fn multiply(&self, right: &Self) -> Self {
        let mut product = Self::default();
        product.add_product(self, right);
        product
    }

    fn add_product(&mut self, left: &Self, right: &Self) {
        for (lp, lc) in left.terms() {
            for (rp, rc) in right.terms() {
                self.accumulate(lp + rp, lc * rc);
            }
        }
    }

    fn accumulate(&mut self, exponent: BigInt, coefficient: BigInt) {
        if coefficient.is_zero() {
            return;
        }
        match self.0.entry(exponent) {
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
