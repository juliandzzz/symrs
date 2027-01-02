use std::collections::{BTreeMap, btree_map::Entry};

use symrs_algebra::{AlgExtElem, RationalFunction};

use super::QuantumGroupError;

pub(super) trait Coefficient: Clone + Eq {
    fn zero(&self) -> Self;
    fn one(&self) -> Self;
    fn is_zero(&self) -> bool;
    fn add(&self, rhs: &Self) -> Result<Self, QuantumGroupError>;
    fn sub(&self, rhs: &Self) -> Result<Self, QuantumGroupError>;
    fn mul(&self, rhs: &Self) -> Result<Self, QuantumGroupError>;
    fn div(&self, rhs: &Self) -> Result<Self, QuantumGroupError>;
    fn neg(&self) -> Self;
    fn signed_power(&self, exponent: i64) -> Result<Self, QuantumGroupError>;
}

impl Coefficient for AlgExtElem {
    fn zero(&self) -> Self {
        self.field().zero()
    }
    fn one(&self) -> Self {
        self.field().one()
    }
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    fn add(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.add(rhs)?)
    }
    fn sub(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.sub(rhs)?)
    }
    fn mul(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.mul(rhs)?)
    }
    fn div(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.div(rhs)?)
    }
    fn neg(&self) -> Self {
        self.neg()
    }
    fn signed_power(&self, exponent: i64) -> Result<Self, QuantumGroupError> {
        Ok(self.pow(exponent)?)
    }
}

impl Coefficient for RationalFunction {
    fn zero(&self) -> Self {
        Self::zero()
    }
    fn one(&self) -> Self {
        Self::one()
    }
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    fn add(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.add(rhs)?)
    }
    fn sub(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.sub(rhs)?)
    }
    fn mul(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.mul(rhs)?)
    }
    fn div(&self, rhs: &Self) -> Result<Self, QuantumGroupError> {
        Ok(self.div(rhs)?)
    }
    fn neg(&self) -> Self {
        self.neg()
    }
    fn signed_power(&self, exponent: i64) -> Result<Self, QuantumGroupError> {
        let magnitude = u32::try_from(exponent.unsigned_abs())
            .map_err(|_| QuantumGroupError::Invalid("q exponent exceeds polynomial capacity"))?;
        let value = self.pow(magnitude)?;
        Ok(if exponent < 0 {
            value.reciprocal()?
        } else {
            value
        })
    }
}

pub(super) fn accumulate<K: Ord, C: Coefficient>(
    sum: &mut BTreeMap<K, C>,
    key: K,
    value: C,
) -> Result<(), QuantumGroupError> {
    if value.is_zero() {
        return Ok(());
    }
    match sum.entry(key) {
        Entry::Vacant(slot) => {
            slot.insert(value);
        }
        Entry::Occupied(mut slot) => {
            let updated = slot.get().add(&value)?;
            if updated.is_zero() {
                slot.remove();
            } else {
                slot.insert(updated);
            }
        }
    }
    Ok(())
}

pub(super) fn linear<K: Ord + Copy, L: Ord, C: Coefficient>(
    input: &BTreeMap<K, C>,
    mut basis_image: impl FnMut(K) -> Result<BTreeMap<L, C>, QuantumGroupError>,
) -> Result<BTreeMap<L, C>, QuantumGroupError> {
    let mut result = BTreeMap::new();
    for (&key, weight) in input {
        for (index, value) in basis_image(key)? {
            accumulate(&mut result, index, weight.mul(&value)?)?;
        }
    }
    Ok(result)
}

pub(super) fn bilinear<K: Ord + Copy, L: Ord + Copy, M: Ord, C: Coefficient>(
    left: &BTreeMap<K, C>,
    right: &BTreeMap<L, C>,
    mut product: impl FnMut(K, L) -> Result<BTreeMap<M, C>, QuantumGroupError>,
) -> Result<BTreeMap<M, C>, QuantumGroupError> {
    linear(left, |a| linear(right, |b| product(a, b)))
}

pub(super) fn tensor<K: Ord + Copy, L: Ord + Copy, C: Coefficient>(
    left: &BTreeMap<K, C>,
    right: &BTreeMap<L, C>,
) -> Result<BTreeMap<(K, L), C>, QuantumGroupError> {
    left.iter()
        .flat_map(|(&a, x)| right.iter().map(move |(&b, y)| Ok(((a, b), x.mul(y)?))))
        .collect()
}
