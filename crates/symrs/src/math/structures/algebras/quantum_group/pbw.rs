use std::collections::BTreeMap;

use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use super::{
    QuantumGroupError,
    coefficients::{Coefficient, accumulate, bilinear, linear, tensor},
    serre::number,
};

/// The normal-ordered monomial F^f K^k E^e.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct PbwMonomial {
    f: u32,
    k: i64,
    e: u32,
}

impl PbwMonomial {
    pub const UNIT: Self = Self::new(0, 0, 0);
    pub const F: Self = Self::new(1, 0, 0);
    pub const E: Self = Self::new(0, 0, 1);
    pub const K: Self = Self::new(0, 1, 0);
    pub const K_INVERSE: Self = Self::new(0, -1, 0);
    pub const fn new(f: u32, k: i64, e: u32) -> Self {
        Self { f, k, e }
    }
    pub const fn f_power(self) -> u32 {
        self.f
    }
    pub const fn k_power(self) -> i64 {
        self.k
    }
    pub const fn e_power(self) -> u32 {
        self.e
    }
}

pub type PbwElement = BTreeMap<PbwMonomial, RationalFunction>;
pub type PbwTensor = BTreeMap<(PbwMonomial, PbwMonomial), RationalFunction>;

/// U_q(sl2) with K E K^-1 = q^2 E and Delta(E) = E tensor 1 + K tensor E.
#[derive(Clone, Debug)]
pub struct QuantumSl2(Parameter<RationalFunction>);

impl QuantumSl2 {
    pub fn new(q: &Expr) -> Result<Self, QuantumGroupError> {
        Ok(Self(Parameter::new(
            RationalFunction::from_expr_algebraic(q)?,
            None,
        )?))
    }

    pub fn basis(&self, m: PbwMonomial) -> PbwElement {
        self.0.basis(m)
    }

    pub fn pbw_multiply(
        &self,
        left: &PbwElement,
        right: &PbwElement,
    ) -> Result<PbwElement, QuantumGroupError> {
        self.0.multiply(left, right)
    }

    pub fn coproduct(&self, input: &PbwElement) -> Result<PbwTensor, QuantumGroupError> {
        linear(input, |m| self.0.coproduct(m))
    }

    pub fn counit(&self, input: &PbwElement) -> Result<RationalFunction, QuantumGroupError> {
        Ok(input
            .iter()
            .try_fold(RationalFunction::zero(), |acc, (&m, x)| {
                acc.add(&x.mul(&self.0.counit(m))?)
            })?)
    }

    pub fn antipode(&self, input: &PbwElement) -> Result<PbwElement, QuantumGroupError> {
        linear(input, |m| self.0.antipode(m))
    }

    /// Checks the coalgebra and convolution identities on the supplied monomials,
    /// and the bialgebra and antipode product laws on every pair.
    pub fn verify_hopf_axioms_on(
        &self,
        monomials: &[PbwMonomial],
    ) -> Result<bool, QuantumGroupError> {
        for &a in monomials {
            if !self.0.coalgebra_axioms(a)? {
                return Ok(false);
            }
            let delta_a = self.0.coproduct(a)?;
            let anti_a = self.0.antipode(a)?;
            for &b in monomials {
                let ab = self.0.product(a, b)?;
                if self.coproduct(&ab)? != self.0.tensor_product(&delta_a, &self.0.coproduct(b)?)?
                    || self.counit(&ab)? != self.0.counit(a).mul(&self.0.counit(b))?
                    || self.antipode(&ab)? != self.0.multiply(&self.0.antipode(b)?, &anti_a)?
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Parameter<C> {
    q: C,
    difference: C,
    cutoff: Option<u32>,
}

impl<C: Coefficient> Parameter<C> {
    pub(super) fn new(q: C, cutoff: Option<u32>) -> Result<Self, QuantumGroupError> {
        if q.is_zero() {
            return Err(QuantumGroupError::Invalid("q must be nonzero"));
        }
        let difference = q.sub(&q.signed_power(-1)?)?;
        if difference.is_zero() {
            return Err(QuantumGroupError::Invalid("q-q^-1 must be nonzero"));
        }
        Ok(Self {
            q,
            difference,
            cutoff,
        })
    }

    pub(super) fn product(
        &self,
        left: PbwMonomial,
        right: PbwMonomial,
    ) -> Result<BTreeMap<PbwMonomial, C>, QuantumGroupError> {
        let mut terms = self.basis(right);
        for _ in 0..left.e {
            terms = linear(&terms, |m| self.left_e(m))?;
        }
        let mut product = BTreeMap::new();
        for (m, weight) in terms {
            let f = left.f.checked_add(m.f).ok_or(OVERFLOW)?;
            if self.cutoff.is_some_and(|n| f >= n) {
                continue;
            }
            let k = left.k.checked_add(m.k).ok_or(OVERFLOW)?;
            let exponent = left.k.checked_mul(-2 * i64::from(m.f)).ok_or(OVERFLOW)?;
            accumulate(
                &mut product,
                self.monomial(f, k, m.e),
                weight.mul(&self.q.signed_power(exponent)?)?,
            )?;
        }
        Ok(product)
    }

    pub(super) fn coproduct(
        &self,
        m: PbwMonomial,
    ) -> Result<BTreeMap<(PbwMonomial, PbwMonomial), C>, QuantumGroupError> {
        use PbwMonomial as M;
        let one = self.q.one();
        let df = BTreeMap::from([
            ((M::F, M::K_INVERSE), one.clone()),
            ((M::UNIT, M::F), one.clone()),
        ]);
        let de = BTreeMap::from([((M::E, M::UNIT), one.clone()), ((M::K, M::E), one.clone())]);
        let k = self.monomial(0, m.k, 0);
        let mut delta = BTreeMap::from([((k, k), one)]);
        for _ in 0..m.f {
            delta = self.tensor_product(&df, &delta)?;
        }
        for _ in 0..m.e {
            delta = self.tensor_product(&delta, &de)?;
        }
        Ok(delta)
    }

    pub(super) fn counit(&self, m: PbwMonomial) -> C {
        if m.f == 0 && m.e == 0 {
            self.q.one()
        } else {
            self.q.zero()
        }
    }

    pub(super) fn antipode(
        &self,
        m: PbwMonomial,
    ) -> Result<BTreeMap<PbwMonomial, C>, QuantumGroupError> {
        let minus_one = self.q.one().neg();
        let se = BTreeMap::from([(self.monomial(0, -1, 1), minus_one.clone())]);
        let sf = BTreeMap::from([(self.monomial(1, 1, 0), minus_one)]);
        let mut result = self.basis(self.monomial(0, m.k.checked_neg().ok_or(OVERFLOW)?, 0));
        for _ in 0..m.e {
            result = self.multiply(&se, &result)?;
        }
        for _ in 0..m.f {
            result = self.multiply(&result, &sf)?;
        }
        Ok(result)
    }

    fn coalgebra_axioms(&self, m: PbwMonomial) -> Result<bool, QuantumGroupError> {
        let delta = self.coproduct(m)?;
        let left = linear(&delta, |(a, b)| {
            Ok(self
                .coproduct(a)?
                .into_iter()
                .map(|((i, j), x)| ((i, j, b), x))
                .collect())
        })?;
        let right = linear(&delta, |(a, b)| {
            Ok(self
                .coproduct(b)?
                .into_iter()
                .map(|((i, j), x)| ((a, i, j), x))
                .collect())
        })?;
        if left != right {
            return Ok(false);
        }
        let mut identity = BTreeMap::new();
        accumulate(&mut identity, PbwMonomial::UNIT, self.counit(m))?;
        for flip in [false, true] {
            let epsilon = linear(&delta, |(a, b)| {
                let (a, b) = if flip { (b, a) } else { (a, b) };
                Ok(BTreeMap::from([(b, self.counit(a))]))
            })?;
            let convolution = linear(&delta, |(a, b)| {
                if flip {
                    self.multiply(&self.basis(a), &self.antipode(b)?)
                } else {
                    self.multiply(&self.antipode(a)?, &self.basis(b))
                }
            })?;
            if epsilon != self.basis(m) || convolution != identity {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn left_e(&self, m: PbwMonomial) -> Result<BTreeMap<PbwMonomial, C>, QuantumGroupError> {
        let mut result = BTreeMap::new();
        let e = m.e.checked_add(1).ok_or(OVERFLOW)?;
        if self.cutoff.is_none_or(|n| e < n) {
            let exponent = m.k.checked_mul(-2).ok_or(OVERFLOW)?;
            accumulate(
                &mut result,
                self.monomial(m.f, m.k, e),
                self.q.signed_power(exponent)?,
            )?;
        }
        if m.f != 0 {
            // E F^f = F^f E + [f] F^(f-1)(q^(1-f)K - q^(f-1)K^-1)/(q-q^-1).
            let scale = number(i64::from(m.f), &self.q)?.div(&self.difference)?;
            let shift = i64::from(m.f) - 1;
            for (step, coeff) in [
                (1, scale.mul(&self.q.signed_power(-shift)?)?),
                (-1, scale.mul(&self.q.signed_power(shift)?)?.neg()),
            ] {
                accumulate(
                    &mut result,
                    self.monomial(m.f - 1, m.k.checked_add(step).ok_or(OVERFLOW)?, m.e),
                    coeff,
                )?;
            }
        }
        Ok(result)
    }

    fn basis(&self, m: PbwMonomial) -> BTreeMap<PbwMonomial, C> {
        BTreeMap::from([(self.monomial(m.f, m.k, m.e), self.q.one())])
    }

    fn monomial(&self, f: u32, k: i64, e: u32) -> PbwMonomial {
        PbwMonomial::new(f, self.cutoff.map_or(k, |n| k.rem_euclid(i64::from(n))), e)
    }

    fn multiply(
        &self,
        left: &BTreeMap<PbwMonomial, C>,
        right: &BTreeMap<PbwMonomial, C>,
    ) -> Result<BTreeMap<PbwMonomial, C>, QuantumGroupError> {
        bilinear(left, right, |a, b| self.product(a, b))
    }

    fn tensor_product(
        &self,
        left: &BTreeMap<(PbwMonomial, PbwMonomial), C>,
        right: &BTreeMap<(PbwMonomial, PbwMonomial), C>,
    ) -> Result<BTreeMap<(PbwMonomial, PbwMonomial), C>, QuantumGroupError> {
        bilinear(left, right, |(a, b), (c, d)| {
            tensor(&self.product(a, c)?, &self.product(b, d)?)
        })
    }
}

const OVERFLOW: QuantumGroupError = QuantumGroupError::Invalid("PBW exponent overflow");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbw_commutator_and_hopf_compatibility() {
        use PbwMonomial as M;
        let uq = QuantumSl2::new(&Expr::symbol("q")).unwrap();
        let ef = uq.pbw_multiply(&uq.basis(M::E), &uq.basis(M::F)).unwrap();
        assert_eq!(ef[&M::new(1, 0, 1)], RationalFunction::one());
        assert_eq!(ef[&M::K], uq.0.difference.reciprocal().unwrap());
        assert_eq!(ef[&M::K_INVERSE], ef[&M::K].neg());
        assert!(
            uq.verify_hopf_axioms_on(&[M::UNIT, M::E, M::F, M::K, M::K_INVERSE, M::new(1, 0, 1)])
                .unwrap()
        );
    }
}
