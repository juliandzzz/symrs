//! Cyclic and BCH ideals, Reed–Muller evaluation codes and Tanner edge codes.

use std::collections::BTreeSet;

use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_algebra::modular::{
    Zp64,
    finite_field::{FiniteFieldPolynomial, PrimeField},
};

use super::AdvancedCodeError;
use crate::coding::{LinearCode, MAX_LINEAR_CODE_LENGTH};
use crate::ext_field::{ExtFieldElem, FiniteExtField};

/// The ideal `(g)` in `F_p[X]/(X^n-1)`, with `h = (X^n-1)/g`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CyclicCode {
    code: LinearCode,
    generator: FiniteFieldPolynomial,
    parity_check: FiniteFieldPolynomial,
    designed_distance: Option<usize>,
}

impl CyclicCode {
    pub fn new(length: usize, generator: FiniteFieldPolynomial) -> Result<Self, AdvancedCodeError> {
        if !(1..=MAX_LINEAR_CODE_LENGTH).contains(&length)
            || generator.leading_coefficient() != Some(1)
        {
            return Err(AdvancedCodeError::Parameters);
        }
        let field = generator.field();
        let mut modulus = vec![0; length + 1];
        modulus[0] = field.negate(1);
        modulus[length] = 1;
        let (parity_check, remainder) =
            FiniteFieldPolynomial::from_coefficients(field, &modulus)?.div_rem(&generator)?;
        if !remainder.is_zero() {
            return Err(AdvancedCodeError::Parameters);
        }
        let degree = generator.degree().unwrap();
        let rows: Vec<_> = (0..length - degree)
            .map(|offset| {
                let mut row = vec![0; length];
                row[offset..offset + degree + 1].copy_from_slice(generator.coefficients());
                row
            })
            .collect();
        let code = LinearCode::from_generator(field, length, &rows)?;
        Ok(Self {
            code,
            generator,
            parity_check,
            designed_distance: None,
        })
    }

    /// Uses an exact order-n root beta and zeros beta, …, beta^(distance−1).
    pub fn narrow_sense_bch(
        extension: &FiniteExtField,
        beta: &ExtFieldElem,
        length: usize,
        distance: usize,
    ) -> Result<Self, AdvancedCodeError> {
        if !extension.contains(beta)
            || !(2..=MAX_LINEAR_CODE_LENGTH).contains(&length)
            || !(2..=length).contains(&distance)
            || beta.pow(&BigUint::from(length))? != extension.one()
            || (1..=length / 2).any(|d| {
                length.is_multiple_of(d)
                    && beta
                        .pow(&BigUint::from(d))
                        .expect("bounded exponent and compatible field")
                        == extension.one()
            })
        {
            return Err(AdvancedCodeError::Parameters);
        }
        let field = PrimeField::new(extension.characteristic())?;
        let mut generator = FiniteFieldPolynomial::one(field);
        for exponent in 1..distance {
            let minimal = beta.pow(&BigUint::from(exponent))?.minimal_polynomial()?;
            let common = generator.gcd(&minimal)?;
            let (new_factors, _) = minimal.div_rem(&common)?;
            generator = generator.multiply(&new_factors)?;
        }
        let mut code = Self::new(length, generator)?;
        code.designed_distance = Some(distance);
        Ok(code)
    }

    pub const fn linear_code(&self) -> &LinearCode {
        &self.code
    }
    pub const fn generator(&self) -> &FiniteFieldPolynomial {
        &self.generator
    }
    pub const fn parity_check(&self) -> &FiniteFieldPolynomial {
        &self.parity_check
    }
    pub const fn designed_distance(&self) -> Option<usize> {
        self.designed_distance
    }
}

/// Binary RM(r,m), obtained by evaluating degree-at-most-r squarefree monomials.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReedMullerCode {
    code: LinearCode,
    minimum_distance: usize,
}

impl ReedMullerCode {
    pub fn new(order: u32, variables: u32) -> Result<Self, AdvancedCodeError> {
        let length = 1_usize
            .checked_shl(variables)
            .filter(|&n| n <= MAX_LINEAR_CODE_LENGTH)
            .ok_or(AdvancedCodeError::Parameters)?;
        if order > variables {
            return Err(AdvancedCodeError::Parameters);
        }
        let rows: Vec<_> = (0..length)
            .filter(|mask| mask.count_ones() <= order)
            .map(|mask| {
                (0..length)
                    .map(|point| u64::from(point & mask == mask))
                    .collect()
            })
            .collect();
        let code = LinearCode::from_generator(PrimeField::new(2).unwrap(), length, &rows)?;
        Ok(Self {
            code,
            minimum_distance: 1 << (variables - order),
        })
    }

    pub const fn linear_code(&self) -> &LinearCode {
        &self.code
    }
    pub const fn minimum_distance(&self) -> usize {
        self.minimum_distance
    }
}

/// Edge symbols on a simple balanced regular bipartite graph. Each vertex sees
/// the same local code with incident edges ordered by their input positions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TannerCode {
    code: LinearCode,
    vertices_per_side: usize,
    degree: usize,
}

impl TannerCode {
    pub fn new(
        vertices_per_side: usize,
        edges: &[(usize, usize)],
        local: &LinearCode,
    ) -> Result<Self, AdvancedCodeError> {
        let degree = local.length();
        if vertices_per_side == 0
            || vertices_per_side.checked_mul(degree) != Some(edges.len())
            || edges.len() > MAX_LINEAR_CODE_LENGTH
        {
            return Err(AdvancedCodeError::Parameters);
        }
        let mut incident = vec![Vec::new(); 2 * vertices_per_side];
        let mut edges_seen = BTreeSet::new();
        for (index, &(left, right)) in edges.iter().enumerate() {
            if left >= vertices_per_side
                || right >= vertices_per_side
                || !edges_seen.insert((left, right))
            {
                return Err(AdvancedCodeError::Parameters);
            }
            incident[left].push(index);
            incident[vertices_per_side + right].push(index);
        }
        if incident.iter().any(|e| e.len() != degree) {
            return Err(AdvancedCodeError::Parameters);
        }
        let parity = local.parity_check();
        let checks = parity.len();
        let triplets = incident.iter().enumerate().flat_map(|(vertex, incident)| {
            parity.iter().enumerate().flat_map(move |(r, check)| {
                incident
                    .iter()
                    .zip(check)
                    .map(move |(&edge, &c)| (vertex * checks + r, edge, c))
            })
        });
        let kernel = SparseMatrixZp64::from_triplets(
            Zp64::new(local.field().characteristic()).unwrap(),
            incident.len() * parity.len(),
            edges.len(),
            triplets,
        )
        .expect("Tanner check indices are in range")
        .try_nullspace()
        .map_err(crate::coding::LinearCodeError::from)?
        .ok_or(AdvancedCodeError::Budget)?;
        let code = LinearCode::from_generator(local.field(), edges.len(), &kernel)?;
        Ok(Self {
            code,
            vertices_per_side,
            degree,
        })
    }

    pub const fn linear_code(&self) -> &LinearCode {
        &self.code
    }

    /// Lower bound from the expander mixing lemma. The local distance lower
    /// bound and the bound on the second singular value must be independently certified.
    pub fn mixing_distance_bound(
        &self,
        local_distance: usize,
        second_singular_value: &BigRational,
    ) -> Result<usize, AdvancedCodeError> {
        if !(1..=self.degree).contains(&local_distance) || second_singular_value.is_negative() {
            return Err(AdvancedCodeError::Parameters);
        }
        let gap = BigRational::from_integer(local_distance.into()) - second_singular_value;
        if !gap.is_positive() {
            return Ok(1);
        }
        let vertices = (gap * num_bigint::BigInt::from(self.vertices_per_side)
            / num_bigint::BigInt::from(self.degree))
        .ceil()
        .to_integer();
        Ok(vertices.to_usize().unwrap() * local_distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coding::DistanceBudget;

    #[test]
    fn binary_bch_hamming_generator_and_reed_muller_distance_are_exact() {
        let field = FiniteExtField::new(2, &[1, 1, 0, 1]).unwrap();
        let beta = field.element(&[0, 1]).unwrap();
        let code = CyclicCode::narrow_sense_bch(&field, &beta, 7, 3).unwrap();
        assert_eq!(code.generator().coefficients(), &[1, 1, 0, 1]);
        assert_eq!(
            code.generator()
                .multiply(code.parity_check())
                .unwrap()
                .coefficients(),
            &[1, 0, 0, 0, 0, 0, 0, 1]
        );
        assert_eq!(code.designed_distance(), Some(3));
        assert_eq!(
            code.linear_code().minimum_distance(DistanceBudget::new(32)),
            Ok(Some(3))
        );
        let rm = ReedMullerCode::new(1, 3).unwrap();
        assert_eq!(
            (rm.linear_code().dimension(), rm.minimum_distance()),
            (4, 4)
        );
        assert_eq!(
            rm.linear_code().minimum_distance(DistanceBudget::new(32)),
            Ok(Some(4))
        );
    }

    #[test]
    fn complete_bipartite_repetition_code_attains_mixing_bound() {
        let field = PrimeField::new(2).unwrap();
        let local = LinearCode::from_generator(field, 3, &[vec![1; 3]]).unwrap();
        let edges: Vec<_> = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).collect();
        let tanner = TannerCode::new(3, &edges, &local).unwrap();
        assert_eq!(tanner.linear_code().dimension(), 1);
        assert_eq!(
            tanner.mixing_distance_bound(3, &BigRational::default()),
            Ok(9)
        );
        assert_eq!(
            tanner
                .linear_code()
                .minimum_distance(DistanceBudget::new(2)),
            Ok(Some(9))
        );
    }
}
