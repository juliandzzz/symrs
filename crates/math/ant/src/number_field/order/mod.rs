use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::modular::Zp64;
use symrs_algebra::ntheory::factor_int;

use super::lattice::{
    combination, coordinates, hnf_index, integer_basis, integer_coordinates, rational_rows,
};
use super::power_basis::{mul_reduced, norm_in_power_basis};
use super::residue::ResidueAlgebra;
use crate::{AntError, Result};

#[derive(Debug)]
pub(super) struct Order {
    products: Vec<Vec<BigInt>>,
    one: Vec<BigInt>,
}

pub(super) struct MaximalOrder {
    pub(super) order: Order,
    pub(super) integral_basis: Vec<Vec<BigRational>>,
    pub(super) discriminant: BigInt,
    pub(super) index: BigInt,
}

impl Order {
    pub(super) fn maximal(modulus: &UniPolynomial) -> Result<MaximalOrder> {
        let degree = modulus.coefficients().len() - 1;
        let derivative = modulus.derivative();
        let resultant = norm_in_power_basis(modulus, derivative.coefficients());
        let mut discriminant = if (degree / 2).is_multiple_of(2) {
            resultant.to_integer()
        } else {
            -resultant.to_integer()
        };
        let word = discriminant
            .magnitude()
            .to_u64()
            .ok_or(AntError::ResourceLimit(
                "power-basis discriminant exceeds u64",
            ))?;
        let identity: Vec<_> = integer_basis(degree, &BigInt::one()).collect();
        let mut integral_basis = rational_rows(&identity);
        let mut order = Self::from_basis(modulus, &integral_basis);
        let mut index = BigInt::one();
        for (prime, valuation) in factor_int(&BigUint::from(word)) {
            if valuation < 2 {
                continue;
            }
            let prime = prime.to_u64().expect("factor of a u64 discriminant");
            let field = Zp64::new(prime).expect("exact word-size factorization yields primes");
            let prime_square = BigInt::from(prime).pow(2);
            while discriminant.is_multiple_of(&prime_square) {
                let Some((numerators, step_index)) = order.round_two_step(field)? else {
                    break;
                };
                discriminant /= &step_index * &step_index;
                index *= step_index;
                let denominator = BigInt::from(prime);
                integral_basis = numerators
                    .iter()
                    .map(|row| {
                        combination(&integral_basis, row)
                            .into_iter()
                            .map(|entry| entry / &denominator)
                            .collect()
                    })
                    .collect();
                order = Self::from_basis(modulus, &integral_basis);
            }
        }
        Ok(MaximalOrder {
            order,
            integral_basis,
            discriminant,
            index,
        })
    }

    fn from_basis(modulus: &UniPolynomial, basis: &[Vec<BigRational>]) -> Self {
        let degree = basis.len();
        let mut one = vec![BigRational::zero(); degree];
        one[0] = BigRational::one();
        let one = integer_coordinates(coordinates(basis, one)).expect("an order contains 1");
        let mut products = vec![Vec::new(); degree * degree];
        for (i, left) in basis.iter().enumerate() {
            for j in i..degree {
                let power = mul_reduced(modulus, left, &basis[j]);
                let product = integer_coordinates(coordinates(basis, power))
                    .expect("an order is closed under multiplication");
                products[i * degree + j] = product.clone();
                products[j * degree + i] = product;
            }
        }
        Self { products, one }
    }

    pub(super) fn degree(&self) -> usize {
        self.one.len()
    }

    pub(super) fn residue_algebra(&self, field: Zp64) -> ResidueAlgebra {
        ResidueAlgebra::new(field, &self.products, &self.one)
    }

    fn round_two_step(&self, field: Zp64) -> Result<Option<(Vec<Vec<BigInt>>, BigInt)>> {
        let algebra = self.residue_algebra(field);
        let radical = algebra.lift_subspace(algebra.kernel(&algebra.stable_frobenius()))?;
        let radical_rational = rational_rows(&radical);
        let degree = self.degree();
        // For J = rad(pR), any endomorphism lies in p^-1 R since p belongs to J.
        // In the basis of J, the constraints on its numerator are X*J = 0 mod pJ.
        let conditions: Vec<_> = (0..degree)
            .map(|i| {
                radical
                    .iter()
                    .flat_map(|row| {
                        let product = self.product_by_basis(i, row);
                        let in_radical = coordinates(
                            &radical_rational,
                            product.into_iter().map(BigRational::from_integer).collect(),
                        );
                        integer_coordinates(in_radical).expect("the p-radical is an ideal")
                    })
                    .map(|entry| algebra.residue(&entry))
                    .collect()
            })
            .collect();
        let numerator_kernel = algebra.kernel(&conditions);
        if numerator_kernel.is_empty() {
            return Ok(None);
        }
        let enlarged = algebra.lift_subspace(numerator_kernel)?;
        let prime = BigInt::from(field.characteristic());
        let index = prime.pow(degree as u32) / hnf_index(&enlarged);
        Ok(Some((enlarged, index)))
    }

    pub(super) fn product(&self, left: &[BigInt], right: &[BigInt]) -> Vec<BigInt> {
        let mut product = vec![BigInt::zero(); self.degree()];
        for (i, factor) in left
            .iter()
            .enumerate()
            .filter(|(_, factor)| !factor.is_zero())
        {
            for (out, term) in product.iter_mut().zip(self.product_by_basis(i, right)) {
                *out += factor * term;
            }
        }
        product
    }

    pub(super) fn product_by_basis(&self, index: usize, right: &[BigInt]) -> Vec<BigInt> {
        let degree = self.degree();
        let mut product = vec![BigInt::zero(); degree];
        for (row, factor) in self.products[index * degree..(index + 1) * degree]
            .iter()
            .zip(right)
            .filter(|(_, factor)| !factor.is_zero())
        {
            for (out, coefficient) in product.iter_mut().zip(row) {
                *out += coefficient * factor;
            }
        }
        product
    }
}
