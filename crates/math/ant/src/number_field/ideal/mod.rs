use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Zero};

use super::lattice::{
    check_transform_size, congruence_kernel, hnf_index, integer_basis, integer_kernel, row_hermite,
};
use super::order::Order;
use crate::{AntError, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct IdealLattice {
    basis: Vec<Vec<BigInt>>,
    norm: BigInt,
}

impl IdealLattice {
    pub(super) fn zero() -> Self {
        Self {
            basis: Vec::new(),
            norm: BigInt::zero(),
        }
    }

    pub(super) fn unit(degree: usize) -> Self {
        Self {
            basis: integer_basis(degree, &BigInt::one()).collect(),
            norm: BigInt::one(),
        }
    }

    pub(super) fn from_hermite(basis: Vec<Vec<BigInt>>) -> Self {
        if basis.is_empty() {
            return Self::zero();
        }
        Self {
            norm: hnf_index(&basis),
            basis,
        }
    }

    pub(super) fn generated_by(
        order: &Order,
        generators: impl ExactSizeIterator<Item = Result<Vec<BigInt>>>,
    ) -> Result<Self> {
        let degree = order.degree();
        let rows = generators
            .len()
            .checked_mul(degree)
            .ok_or(AntError::ResourceLimit("ideal generator count"))?;
        check_transform_size(rows)?;
        let mut products = Vec::with_capacity(rows);
        for coordinates in generators {
            let coordinates = coordinates?;
            products.extend((0..degree).map(|i| order.product_by_basis(i, &coordinates)));
        }
        Self::from_generators(products, degree)
    }

    pub(super) fn basis(&self) -> &[Vec<BigInt>] {
        &self.basis
    }

    pub(super) fn norm(&self) -> &BigInt {
        &self.norm
    }

    pub(super) fn contains_lattice(&self, other: &Self) -> bool {
        other.basis.iter().all(|row| self.contains(row.clone()))
    }

    pub(super) fn add(&self, other: &Self, degree: usize) -> Result<Self> {
        Self::from_generators(
            self.basis.iter().chain(&other.basis).cloned().collect(),
            degree,
        )
    }

    pub(super) fn add_scaled(
        &self,
        scale: &BigInt,
        other: &Self,
        other_scale: &BigInt,
        degree: usize,
    ) -> Result<Self> {
        let rows = self
            .basis
            .iter()
            .map(|row| row.iter().map(|entry| entry * scale).collect())
            .chain(
                other
                    .basis
                    .iter()
                    .map(|row| row.iter().map(|entry| entry * other_scale).collect()),
            )
            .collect();
        Self::from_generators(rows, degree)
    }

    pub(super) fn scale(&mut self, scale: &BigInt) {
        if !scale.is_one() {
            for entry in self.basis.iter_mut().flatten() {
                *entry *= scale;
            }
            self.norm *= scale.pow(self.basis.len() as u32);
        }
    }

    pub(super) fn cancel_denominator(&mut self, denominator: &mut BigInt) {
        let common_factor = self
            .basis
            .iter()
            .flatten()
            .fold(denominator.clone(), |gcd, entry| gcd.gcd(entry));
        if !common_factor.is_one() {
            for entry in self.basis.iter_mut().flatten() {
                *entry /= &common_factor;
            }
            self.norm /= common_factor.pow(self.basis.len() as u32);
            *denominator /= common_factor;
        }
    }

    pub(super) fn mul(&self, other: &Self, order: &Order) -> Result<Self> {
        check_transform_size(self.basis.len() * other.basis.len())?;
        let products = self
            .basis
            .iter()
            .flat_map(|left| other.basis.iter().map(|right| order.product(left, right)))
            .collect();
        Self::from_generators(products, order.degree())
    }

    pub(super) fn intersection(&self, other: &Self, degree: usize) -> Result<Self> {
        let width = self.basis.len() + other.basis.len();
        // Integer relations between the two bases project to their common elements.
        let relations = (0..degree)
            .map(|i| {
                self.basis
                    .iter()
                    .map(|row| row[i].clone())
                    .chain(other.basis.iter().map(|row| -&row[i]))
                    .collect()
            })
            .collect();
        let generators = integer_kernel(relations, width)?
            .into_iter()
            .map(|relation| {
                let mut element = vec![BigInt::zero(); degree];
                for (row, weight) in self.basis.iter().zip(relation) {
                    for (value, entry) in element.iter_mut().zip(row) {
                        *value += entry * &weight;
                    }
                }
                element
            })
            .collect();
        Self::from_generators(generators, degree)
    }

    pub(super) fn complement(&self, order: &Order) -> Result<Self> {
        if self.norm.is_zero() {
            return Err(AntError::InvalidInput("the zero ideal has no complement"));
        }
        let degree = order.degree();
        check_transform_size(degree * degree)?;
        // X belongs to the complement iff X I is zero modulo N(I) O_K.
        let mut conditions = Vec::with_capacity(degree * degree);
        for generator in &self.basis {
            let block: Vec<_> = (0..degree)
                .map(|i| order.product_by_basis(i, generator))
                .collect();
            conditions.extend(
                (0..degree).map(|i| block.iter().map(|column| column[i].clone()).collect()),
            );
        }
        let generators = congruence_kernel(conditions, degree, self.norm())?;
        Self::from_generators(generators, degree)
    }

    fn from_generators(rows: Vec<Vec<BigInt>>, degree: usize) -> Result<Self> {
        Ok(Self::from_hermite(row_hermite(rows, degree)?))
    }

    pub(super) fn contains(&self, element: Vec<BigInt>) -> bool {
        self.remainder(element).iter().all(Zero::is_zero)
    }

    pub(super) fn remainder(&self, mut element: Vec<BigInt>) -> Vec<BigInt> {
        for (i, row) in self.basis.iter().enumerate() {
            let quotient = element[i].div_floor(&row[i]);
            for (value, entry) in element[i..].iter_mut().zip(&row[i..]) {
                *value -= entry * &quotient;
            }
        }
        element
    }
}
