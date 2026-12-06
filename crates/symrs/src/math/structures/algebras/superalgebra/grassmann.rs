use std::collections::{BTreeMap, btree_map::Entry};

use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use super::{Parity, SuperalgebraError};

/// Exact exterior algebra on up to 128 generators over the rational-function field.
/// A bit mask denotes the product of its generators in ascending index order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Grassmann(BTreeMap<u128, RationalFunction>);

impl Grassmann {
    pub fn from_expr(scalar: &Expr) -> Result<Self, SuperalgebraError> {
        Ok(Self::scalar(RationalFunction::from_expr_algebraic(scalar)?))
    }

    pub fn generator(index: u32) -> Result<Self, SuperalgebraError> {
        let mask = 1u128.checked_shl(index).ok_or(SuperalgebraError::Invalid(
            "Grassmann generator index exceeds 127",
        ))?;
        Ok(Self(BTreeMap::from([(mask, RationalFunction::one())])))
    }

    pub fn terms(&self) -> impl Iterator<Item = (u128, &RationalFunction)> {
        self.0.iter().map(|(&mask, x)| (mask, x))
    }

    pub fn body(&self) -> RationalFunction {
        self.0
            .get(&0)
            .cloned()
            .unwrap_or_else(RationalFunction::zero)
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub fn add(&self, other: &Self) -> Result<Self, SuperalgebraError> {
        let mut result = self.clone();
        for (mask, x) in other.terms() {
            result.accumulate(mask, x.clone())?;
        }
        Ok(result)
    }

    pub fn neg(&self) -> Self {
        Self(self.terms().map(|(mask, x)| (mask, x.neg())).collect())
    }

    pub fn mul(&self, other: &Self) -> Result<Self, SuperalgebraError> {
        let mut result = Self::default();
        for (a, x) in self.terms() {
            for (b, y) in other.terms().filter(|(b, _)| a & b == 0) {
                let coefficient = x.mul(y)?;
                result.accumulate(
                    a | b,
                    if odd_swaps(a, b) {
                        coefficient.neg()
                    } else {
                        coefficient
                    },
                )?;
            }
        }
        Ok(result)
    }

    pub fn inverse(&self) -> Result<Self, SuperalgebraError> {
        let inverse_body = Self::scalar(self.body().reciprocal()?);
        let soul = Self(
            self.0
                .iter()
                .filter(|&(&mask, _)| mask != 0)
                .map(|(&mask, value)| (mask, value.clone()))
                .collect(),
        );
        let step = soul.mul(&inverse_body)?.neg();
        let mut power = inverse_body;
        let mut result = power.clone();
        loop {
            power = power.mul(&step)?;
            if power.is_zero() {
                return Ok(result);
            }
            result = result.add(&power)?;
        }
    }

    pub(super) fn one() -> Self {
        Self::scalar(RationalFunction::one())
    }

    pub(super) fn has_parity(&self, parity: Parity) -> bool {
        self.0
            .keys()
            .all(|mask| mask.count_ones().is_multiple_of(2) == (parity == Parity::Even))
    }

    fn scalar(x: RationalFunction) -> Self {
        if x.is_zero() {
            Self::default()
        } else {
            Self(BTreeMap::from([(0, x)]))
        }
    }

    fn accumulate(
        &mut self,
        mask: u128,
        coefficient: RationalFunction,
    ) -> Result<(), SuperalgebraError> {
        if coefficient.is_zero() {
            return Ok(());
        }
        match self.0.entry(mask) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                let value = slot.get().add(&coefficient)?;
                if value.is_zero() {
                    slot.remove();
                } else {
                    slot.insert(value);
                }
            }
        }
        Ok(())
    }
}

fn odd_swaps(mut a: u128, b: u128) -> bool {
    let mut odd = false;
    while a != 0 {
        let smallest = a.isolate_lowest_one();
        odd ^= !(b & (smallest - 1)).count_ones().is_multiple_of(2);
        a ^= smallest;
    }
    odd
}
