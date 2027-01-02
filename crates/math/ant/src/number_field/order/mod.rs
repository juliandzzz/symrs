use crate::certification::certified_factors;
use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::modular::Zp64;
use symrs_algebra::ntheory::sieve_primes;

use super::lattice::{
    combination, congruence_kernel, coordinates, hnf_index, integer_basis, integer_coordinates,
    rational_rows, row_hermite,
};
use super::power_basis::mul_reduced;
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
    pub(super) fn maximal(
        modulus: &UniPolynomial,
        mut discriminant: BigInt,
    ) -> Result<MaximalOrder> {
        let degree = modulus.coefficients().len() - 1;
        if degree == 2 {
            return Self::quadratic(modulus, discriminant);
        }
        let identity: Vec<_> = integer_basis(degree, &BigInt::one()).collect();
        let mut integral_basis = rational_rows(&identity);
        let mut order = Self::from_basis(modulus, &integral_basis)?;
        let mut index = BigInt::one();
        for (prime, valuation) in certified_factors(discriminant.magnitude())? {
            if valuation < 2 {
                continue;
            }
            let prime = BigInt::from(prime);
            let prime_square = prime.pow(2);
            while discriminant.is_multiple_of(&prime_square) {
                let Some((numerators, step_index)) = order.round_two_step(&prime)? else {
                    break;
                };
                discriminant /= &step_index * &step_index;
                index *= step_index;
                let denominator = &prime;
                integral_basis = numerators
                    .iter()
                    .map(|row| {
                        combination(&integral_basis, row)
                            .into_iter()
                            .map(|entry| entry / denominator)
                            .collect()
                    })
                    .collect();
                order = Self::from_basis(modulus, &integral_basis)?;
            }
        }
        Ok(MaximalOrder {
            order,
            integral_basis,
            discriminant,
            index,
        })
    }

    fn quadratic(modulus: &UniPolynomial, discriminant: BigInt) -> Result<MaximalOrder> {
        let (radicand, scale) = quadratic_squarefree_part(discriminant)?;
        let b = modulus.coefficient(1).to_integer();
        // The defining generator is (−b + scale·√radicand)/2.
        let (denominator, constant, discriminant, index) = if radicand.mod_floor(&4.into()).is_one()
        {
            (&scale * 2_u32, &b + &scale, radicand, scale)
        } else {
            (scale.clone(), b, radicand * 4_u32, scale / 2_u32)
        };
        let numerators = row_hermite(
            vec![
                vec![denominator.clone(), BigInt::zero()],
                vec![constant, BigInt::from(2)],
            ],
            2,
        )?;
        let integral_basis = numerators
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|n| BigRational::new(n, denominator.clone()))
                    .collect()
            })
            .collect::<Vec<_>>();
        Ok(MaximalOrder {
            order: Self::from_basis(modulus, &integral_basis)?,
            integral_basis,
            discriminant,
            index,
        })
    }

    fn from_basis(modulus: &UniPolynomial, basis: &[Vec<BigRational>]) -> Result<Self> {
        let degree = basis.len();
        let mut one = vec![BigRational::zero(); degree];
        one[0] = BigRational::one();
        let one = integer_coordinates(coordinates(basis, one)).expect("an order contains 1");
        let size = degree
            .checked_mul(degree)
            .ok_or(AntError::ResourceLimit("order product table"))?;
        let mut products = Vec::new();
        products
            .try_reserve_exact(size)
            .map_err(|_| AntError::ResourceLimit("order product table"))?;
        products.resize_with(size, Vec::new);
        for (i, left) in basis.iter().enumerate() {
            symrs_core::check_cancelled()?;
            for j in i..degree {
                let power = mul_reduced(modulus, left, &basis[j]);
                let product = integer_coordinates(coordinates(basis, power))
                    .expect("an order is closed under multiplication");
                products[i * degree + j] = product.clone();
                products[j * degree + i] = product;
            }
        }
        Ok(Self { products, one })
    }

    pub(super) fn degree(&self) -> usize {
        self.one.len()
    }

    pub(super) fn residue_algebra(&self, field: Zp64) -> ResidueAlgebra {
        ResidueAlgebra::new(field, &self.products, &self.one)
    }

    fn round_two_step(&self, prime: &BigInt) -> Result<Option<(Vec<Vec<BigInt>>, BigInt)>> {
        let degree = self.degree();
        let algebra = prime
            .to_u64()
            .and_then(Zp64::new)
            .map(|p| self.residue_algebra(p));
        let radical = if let Some(algebra) = &algebra {
            algebra.lift_subspace(algebra.kernel(&algebra.stable_frobenius())?)?
        } else {
            // In characteristic > degree every local multiplicity is invertible,
            // so the radical of the trace pairing is precisely the nilradical.
            let traces: Vec<BigInt> = self
                .products
                .chunks_exact(degree)
                .map(|rows| rows.iter().enumerate().map(|(j, row)| &row[j]).sum())
                .collect();
            let trace_form = self
                .products
                .chunks_exact(degree)
                .map(|rows| {
                    rows.iter()
                        .map(|row| {
                            row.iter()
                                .zip(&traces)
                                .map(|(x, t)| x * t)
                                .sum::<BigInt>()
                                .mod_floor(prime)
                        })
                        .collect()
                })
                .collect();
            row_hermite(congruence_kernel(trace_form, degree, prime)?, degree)?
        };
        let radical_rational = rational_rows(&radical);
        // For J = rad(pR), any endomorphism lies in p^-1 R since p belongs to J.
        // In the basis of J, the constraints on its numerator are X*J = 0 mod pJ.
        let conditions: Vec<Vec<BigInt>> = (0..degree)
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
                    .collect()
            })
            .collect();
        let enlarged = if let Some(algebra) = algebra {
            let columns: Vec<_> = conditions
                .iter()
                .map(|col| col.iter().map(|x| algebra.residue(x)).collect())
                .collect();
            let kernel = algebra.kernel(&columns)?;
            if kernel.is_empty() {
                return Ok(None);
            }
            algebra.lift_subspace(kernel)?
        } else {
            let rows = (0..degree * degree)
                .map(|i| {
                    conditions
                        .iter()
                        .map(|col| col[i].mod_floor(prime))
                        .collect()
                })
                .collect();
            row_hermite(congruence_kernel(rows, degree, prime)?, degree)?
        };
        let index = prime.pow(degree as u32) / hnf_index(&enlarged);
        Ok((!index.is_one()).then_some((enlarged, index)))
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

fn quadratic_squarefree_part(discriminant: BigInt) -> Result<(BigInt, BigInt)> {
    let (scale, _) = weighted_roots(discriminant.magnitude(), 2)?;
    Ok((discriminant / scale.pow(2), scale))
}

/// Return the monic integral model for β = scale · α. The numerator is
/// the least positive multiplier making α integral; the denominator removes
/// any remaining integral dilation before factoring the discriminant.
pub(super) fn integral_model(modulus: &UniPolynomial) -> Result<(UniPolynomial, BigRational)> {
    let coefficients = modulus.coefficients();
    let weighted = coefficients.iter().rev().enumerate().skip(1);
    let mut multiplier = BigInt::one();
    for (weight, c) in weighted.clone() {
        if !c.is_integer() {
            let (_, multiple) = weighted_roots(c.denom().magnitude(), weight as u32)?;
            multiplier = multiplier.lcm(&multiple);
        }
    }
    let mut divisor = BigInt::zero();
    // A quadratic already has a direct square-class algorithm.
    if coefficients.len() > 3 {
        let integral: Vec<BigInt> = weighted
            .map(|(weight, c)| c.numer() * (multiplier.pow(weight as u32) / c.denom()))
            .collect();
        divisor = integral.iter().fold(BigInt::zero(), |g, c| g.gcd(c));
        for (i, c) in integral.iter().enumerate() {
            if divisor.is_one() || divisor.is_zero() {
                break;
            }
            let weight = (i + 1) as u32;
            let power = divisor.pow(weight);
            let common = power.gcd(c);
            if common != power {
                (divisor, _) = weighted_roots(common.magnitude(), weight)?;
            }
        }
    }
    let scale = BigRational::new(multiplier, divisor.max(BigInt::one()));
    let mut power = BigRational::one();
    let mut model = coefficients.to_vec();
    for c in model.iter_mut().rev() {
        *c *= &power;
        debug_assert!(c.is_integer());
        power *= &scale;
    }
    Ok((model.into_iter().collect(), scale))
}

/// For positive d, find the largest a with a^w | d and the least b with
/// d | b^w. The exponents of a,b are the floor and ceiling of v_p(d)/w.
fn weighted_roots(d: &BigUint, weight: u32) -> Result<(BigInt, BigInt)> {
    if weight == 1 || d.is_one() {
        return Ok((d.clone().into(), d.clone().into()));
    }
    let mut lower = BigUint::ONE;
    let mut upper = BigUint::ONE;
    let mut remaining = d.clone();
    if d.bits() > u64::from(u64::BITS) {
        // A small coefficient times a huge perfect power need not be factored.
        for p in sieve_primes(97) {
            let mut valuation = 0_u32;
            while (&remaining % p).is_zero() {
                remaining /= p;
                valuation += 1;
            }
            if valuation > 0 {
                lower *= BigUint::from(p).pow(valuation / weight);
                upper *= BigUint::from(p).pow(valuation.div_ceil(weight));
            }
        }
        let root = remaining.nth_root(weight);
        if root.pow(weight) == remaining {
            return Ok(((lower * &root).into(), (upper * root).into()));
        }
    }
    for (p, v) in certified_factors(&remaining)? {
        lower *= p.pow(v / weight);
        upper *= p.pow(v.div_ceil(weight));
    }
    Ok((lower.into(), upper.into()))
}
