//! KZG commitments over two nondegenerately paired elliptic torsion subgroups.

use num_bigint::BigUint;
use symrs_algebra::modular::finite_field::{
    FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE, PrimeField,
};

use crate::ecc::{PrimeCurve, PrimePoint};

use super::{CommitmentError, evaluate, interpolate, vanishing};

/// Trusted-setup powers on two prime-order torsion subgroups. The trapdoor is not retained.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KzgSrs {
    scalar_field: PrimeField,
    max_degree: usize,
    g1: Vec<PrimePoint>,
    g2: Vec<PrimePoint>,
}

/// One quotient commitment for one or more claimed evaluations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KzgOpening {
    pub values: Vec<u64>,
    pub proof: PrimePoint,
}

impl KzgSrs {
    /// Algebraic trusted setup, including a nondegeneracy check with the curve’s Weil pairing.
    /// This exact reference implementation is not constant time or production-ready.
    pub fn setup(
        g1: PrimePoint,
        g2: PrimePoint,
        scalar_field: PrimeField,
        tau: u64,
        max_degree: usize,
        max_points: usize,
    ) -> Result<Self, CommitmentError> {
        let curve = g1.curve();
        let order = scalar_field.characteristic();
        if tau >= order
            || tau == 0
            || max_points == 0
            || max_points > MAX_FINITE_FIELD_DEGREE
            || max_degree > MAX_FINITE_FIELD_DEGREE
            || g2.curve() != curve
            || g1.is_identity()
            || g2.is_identity()
            || curve.weil_pairing(&g1, &g2, order)? == 1
        {
            return Err(CommitmentError::Parameters);
        }
        Ok(Self {
            scalar_field,
            max_degree,
            g1: powers(
                &curve,
                &g1,
                scalar_field,
                tau,
                max_degree.max(max_points - 1),
            )?,
            g2: powers(&curve, &g2, scalar_field, tau, max_points)?,
        })
    }

    pub fn commit(
        &self,
        polynomial: &FiniteFieldPolynomial,
    ) -> Result<PrimePoint, CommitmentError> {
        if polynomial
            .degree()
            .is_some_and(|degree| degree > self.max_degree)
        {
            return Err(CommitmentError::Parameters);
        }
        self.combination(polynomial, &self.g1)
    }

    pub fn open(
        &self,
        polynomial: &FiniteFieldPolynomial,
        points: &[u64],
    ) -> Result<KzgOpening, CommitmentError> {
        self.validate_points(points)?;
        if polynomial.field() != self.scalar_field
            || polynomial
                .degree()
                .is_some_and(|degree| degree > self.max_degree)
        {
            return Err(CommitmentError::Parameters);
        }
        let values: Vec<_> = points.iter().map(|&x| evaluate(polynomial, x)).collect();
        let interpolant = interpolate(self.scalar_field, points, &values)?;
        let divisor = vanishing(self.scalar_field, points)?;
        let (quotient, remainder) = polynomial.subtract(&interpolant)?.div_rem(&divisor)?;
        debug_assert!(remainder.is_zero());
        Ok(KzgOpening {
            values,
            proof: self.commit(&quotient)?,
        })
    }

    /// Checks `e(C − [I(τ)]₁,G₂) = e(proof, [Z(τ)]₂)`, with I the value
    /// interpolant and Z the vanishing polynomial of the opening points.
    pub fn verify(
        &self,
        commitment: &PrimePoint,
        points: &[u64],
        opening: &KzgOpening,
    ) -> Result<bool, CommitmentError> {
        self.validate_points(points)?;
        let curve = self.g1[0].curve();
        let order = self.scalar_field.characteristic();
        if opening.values.len() != points.len()
            || opening.values.iter().any(|&v| v >= order)
            || commitment.curve() != curve
            || opening.proof.curve() != curve
        {
            return Ok(false);
        }
        let order_scalar = BigUint::from(order);
        for point in [commitment, &opening.proof] {
            // Weil pairing is alternating: full torsion membership alone does not enforce G1.
            if !curve.scalar_mul(point, &order_scalar)?.is_identity()
                || curve.weil_pairing(point, &self.g1[0], order)? != 1
            {
                return Ok(false);
            }
        }
        let interpolant = interpolate(self.scalar_field, points, &opening.values)?;
        let divisor = vanishing(self.scalar_field, points)?;
        let difference = curve.add(
            commitment,
            &curve.negate(&self.combination(&interpolant, &self.g1)?)?,
        )?;
        let z_tau = self.combination(&divisor, &self.g2)?;
        Ok(curve.weil_pairing(&difference, &self.g2[0], order)?
            == curve.weil_pairing(&opening.proof, &z_tau, order)?)
    }

    fn validate_points(&self, points: &[u64]) -> Result<(), CommitmentError> {
        if points.is_empty()
            || points.len() >= self.g2.len()
            || points
                .iter()
                .any(|&x| x >= self.scalar_field.characteristic())
            || points
                .iter()
                .enumerate()
                .any(|(i, x)| points[..i].contains(x))
        {
            return Err(CommitmentError::Parameters);
        }
        Ok(())
    }

    fn combination(
        &self,
        polynomial: &FiniteFieldPolynomial,
        powers: &[PrimePoint],
    ) -> Result<PrimePoint, CommitmentError> {
        if polynomial.field() != self.scalar_field || polynomial.coefficients().len() > powers.len()
        {
            return Err(CommitmentError::Parameters);
        }
        let curve = powers[0].curve();
        let mut result = curve.identity();
        for (&scalar, point) in polynomial.coefficients().iter().zip(powers) {
            result = curve.add(&result, &curve.scalar_mul(point, &BigUint::from(scalar))?)?;
        }
        Ok(result)
    }
}

fn powers(
    curve: &PrimeCurve,
    generator: &PrimePoint,
    field: PrimeField,
    tau: u64,
    degree: usize,
) -> Result<Vec<PrimePoint>, CommitmentError> {
    let mut scalar = 1;
    (0..=degree)
        .map(|_| {
            let point = curve.scalar_mul(generator, &BigUint::from(scalar))?;
            scalar = field.multiply(scalar, tau);
            Ok(point)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weil_pairing_verifies_single_and_multipoint_openings_not_false_values_or_subgroups() {
        let field = PrimeField::new(3).unwrap();
        let curve = PrimeCurve::new(PrimeField::new(7).unwrap(), 0, 2).unwrap();
        let (p, q) = (curve.point(0, 3).unwrap(), curve.point(3, 1).unwrap());
        let srs = KzgSrs::setup(p, q, field, 2, 4, 2).unwrap();
        let polynomial = FiniteFieldPolynomial::from_coefficients(field, &[1, 2, 1, 2]).unwrap();
        let commitment = srs.commit(&polynomial).unwrap();
        for points in [&[1][..], &[0, 1]] {
            let mut opening = srs.open(&polynomial, points).unwrap();
            assert!(srs.verify(&commitment, points, &opening).unwrap());
            let mut wrong_subgroup = opening.clone();
            wrong_subgroup.proof = q;
            assert!(!srs.verify(&commitment, points, &wrong_subgroup).unwrap());
            opening.values[0] = field.add(opening.values[0], 1);
            assert!(!srs.verify(&commitment, points, &opening).unwrap());
        }
    }
}
