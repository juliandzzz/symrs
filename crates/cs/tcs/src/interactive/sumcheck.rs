//! Boolean multilinear extensions and public-coin sum-check transcripts.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::Polynomial;
use symrs_algebra::modular::finite_field::PrimeField;

use super::InteractiveError;

/// Tensor-product Lagrange interpolation, with the first variable varying fastest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultilinearExtension {
    field: PrimeField,
    evaluations: Vec<u64>,
}

impl MultilinearExtension {
    pub fn from_boolean_evaluations(
        field: PrimeField,
        evaluations: Vec<u64>,
    ) -> Result<Self, InteractiveError> {
        if !evaluations.len().is_power_of_two() {
            return Err(InteractiveError::Shape);
        }
        if !canonical(field, &evaluations) {
            return Err(InteractiveError::Noncanonical);
        }
        Ok(Self { field, evaluations })
    }

    pub fn variables(&self) -> usize {
        self.evaluations.len().ilog2() as usize
    }

    pub fn evaluate(&self, point: &[u64]) -> Result<u64, InteractiveError> {
        if point.len() != self.variables() {
            return Err(InteractiveError::Shape);
        }
        if !canonical(self.field, point) {
            return Err(InteractiveError::Noncanonical);
        }
        let mut layer = self.evaluations.clone();
        for &x in point {
            fold(self.field, &mut layer, x);
        }
        Ok(layer[0])
    }

    /// Generates all round polynomials by folding the remaining cube in linear time.
    pub fn prove(&self, challenges: &[u64]) -> Result<SumCheckTranscript, InteractiveError> {
        let verifier = SumCheckVerifier::new(self.field, vec![1; self.variables()]);
        verifier.validate_challenges(challenges)?;
        let mut layer = self.evaluations.clone();
        let initial_sum = layer.iter().fold(0, |sum, &y| self.field.add(sum, y));
        let mut rounds = Vec::with_capacity(challenges.len());
        for &x in challenges {
            let [zero, one] = layer
                .as_chunks::<2>()
                .0
                .iter()
                .fold([0, 0], |[zero, one], pair| {
                    [self.field.add(zero, pair[0]), self.field.add(one, pair[1])]
                });
            rounds.push(vec![zero, self.field.subtract(one, zero)]);
            fold(self.field, &mut layer, x);
        }
        Ok(SumCheckTranscript {
            initial_sum,
            rounds,
        })
    }
}

/// Untrusted prover messages. Round coefficients are in ascending monomial order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SumCheckTranscript {
    pub initial_sum: u64,
    pub rounds: Vec<Vec<u64>>,
}

/// Prover for a sparse polynomial over a prime field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SumCheckProver {
    field: PrimeField,
    degree_bounds: Vec<u32>,
    terms: Vec<(Vec<u32>, u64)>,
}

impl SumCheckProver {
    /// Reduces the polynomial coefficients modulo p, rejecting noninvertible denominators.
    pub fn from_polynomial(
        field: PrimeField,
        polynomial: &Polynomial,
    ) -> Result<Self, InteractiveError> {
        let p = BigInt::from(field.characteristic());
        let residue = |x: &BigInt| ((x % &p + &p) % &p).to_u64().unwrap();
        let mut terms = Vec::with_capacity(polynomial.term_count());
        let mut degree_bounds = vec![0; polynomial.variables().len()];
        for (powers, coefficient) in polynomial.terms() {
            let c = field
                .divide(residue(coefficient.numer()), residue(coefficient.denom()))
                .map_err(|_| InteractiveError::BadReduction)?;
            if c != 0 {
                for (&power, bound) in powers.iter().zip(&mut degree_bounds) {
                    *bound = (*bound).max(power);
                }
                terms.push((powers.to_vec(), c));
            }
        }
        Ok(Self {
            field,
            degree_bounds,
            terms,
        })
    }

    pub fn degree_bounds(&self) -> &[u32] {
        &self.degree_bounds
    }

    pub fn evaluate(&self, point: &[u64]) -> Result<u64, InteractiveError> {
        if point.len() != self.degree_bounds.len() {
            return Err(InteractiveError::Shape);
        }
        if !canonical(self.field, point) {
            return Err(InteractiveError::Noncanonical);
        }
        Ok(self.terms.iter().fold(0, |sum, (powers, c)| {
            self.field
                .add(sum, specialize(self.field, powers, point, *c))
        }))
    }

    /// Creates the next message using only the already revealed challenges.
    pub fn round_polynomial(&self, prefix: &[u64]) -> Result<Vec<u64>, InteractiveError> {
        let i = prefix.len();
        let degree = *self.degree_bounds.get(i).ok_or(InteractiveError::Shape)?;
        if !canonical(self.field, prefix) {
            return Err(InteractiveError::Noncanonical);
        }
        let mut coefficients = vec![0; degree as usize + 1];
        for (powers, c) in &self.terms {
            let value = specialize(self.field, &powers[..i], prefix, *c);
            let value = cube_sum(self.field, &powers[i + 1..], value);
            let slot = &mut coefficients[powers[i] as usize];
            *slot = self.field.add(*slot, value);
        }
        Ok(coefficients)
    }

    /// Builds a transcript for a recorded challenge vector.
    pub fn prove(&self, challenges: &[u64]) -> Result<SumCheckTranscript, InteractiveError> {
        SumCheckVerifier::new(self.field, self.degree_bounds.clone())
            .validate_challenges(challenges)?;
        let initial_sum = self.terms.iter().fold(0, |sum, (powers, c)| {
            self.field.add(sum, cube_sum(self.field, powers, *c))
        });
        let rounds = (0..challenges.len())
            .map(|i| self.round_polynomial(&challenges[..i]))
            .collect::<Result<_, _>>()?;
        Ok(SumCheckTranscript {
            initial_sum,
            rounds,
        })
    }
}

/// Verifier parameters must be fixed by the statement, not accepted from the prover.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SumCheckVerifier {
    field: PrimeField,
    degree_bounds: Vec<u32>,
}

impl SumCheckVerifier {
    pub const fn new(field: PrimeField, degree_bounds: Vec<u32>) -> Self {
        Self {
            field,
            degree_bounds,
        }
    }

    /// Perfect completeness: the honest verifier rejects with probability zero.
    pub fn completeness_error(&self) -> BigRational {
        BigRational::zero()
    }

    /// Union-bound error for fresh independent uniform challenges drawn after each message.
    /// This bound does not apply to a challenge vector known in advance to the prover.
    pub fn soundness_error(&self) -> BigRational {
        let p = self.field.characteristic();
        let sum = self
            .degree_bounds
            .iter()
            .fold(0_u64, |sum, &d| sum.saturating_add(d.into()));
        BigRational::new(sum.min(p).into(), p.into())
    }

    /// Checks the claim, every round recurrence, and the final trusted oracle query.
    pub fn verify(
        &self,
        claim: u64,
        challenges: &[u64],
        transcript: &SumCheckTranscript,
        oracle: impl FnOnce(&[u64]) -> Result<u64, InteractiveError>,
    ) -> Result<bool, InteractiveError> {
        self.validate_challenges(challenges)?;
        if transcript.initial_sum != claim
            || claim >= self.field.characteristic()
            || transcript.rounds.len() != challenges.len()
        {
            return Ok(false);
        }
        let mut expected = claim;
        for ((coefficients, &x), &degree) in transcript
            .rounds
            .iter()
            .zip(challenges)
            .zip(&self.degree_bounds)
        {
            if !self.valid_message(coefficients, degree, expected) {
                return Ok(false);
            }
            expected = eval(self.field, coefficients, x);
        }
        Ok(oracle(challenges)? == expected)
    }

    /// Obtains each prover message before requesting the next verifier challenge.
    /// Use fresh independent uniform challenges to obtain the stated soundness bound.
    pub fn verify_interactive(
        &self,
        mut claim: u64,
        mut message: impl FnMut(&[u64]) -> Result<Vec<u64>, InteractiveError>,
        mut challenge: impl FnMut(&[u64], &[u64]) -> u64,
        oracle: impl FnOnce(&[u64]) -> Result<u64, InteractiveError>,
    ) -> Result<bool, InteractiveError> {
        if claim >= self.field.characteristic() {
            return Ok(false);
        }
        let mut prefix = Vec::with_capacity(self.degree_bounds.len());
        for &degree in &self.degree_bounds {
            let coefficients = message(&prefix)?;
            if !self.valid_message(&coefficients, degree, claim) {
                return Ok(false);
            }
            let x = challenge(&prefix, &coefficients);
            if x >= self.field.characteristic() {
                return Err(InteractiveError::Noncanonical);
            }
            claim = eval(self.field, &coefficients, x);
            prefix.push(x);
        }
        Ok(oracle(&prefix)? == claim)
    }

    fn valid_message(&self, coefficients: &[u64], degree: u32, claim: u64) -> bool {
        coefficients.len().saturating_sub(1) <= degree as usize
            && canonical(self.field, coefficients)
            && self.field.add(
                eval(self.field, coefficients, 0),
                eval(self.field, coefficients, 1),
            ) == claim
    }

    fn validate_challenges(&self, challenges: &[u64]) -> Result<(), InteractiveError> {
        if self.degree_bounds.len() != challenges.len() {
            return Err(InteractiveError::Shape);
        }
        if !canonical(self.field, challenges) {
            return Err(InteractiveError::Noncanonical);
        }
        Ok(())
    }
}

fn canonical(field: PrimeField, values: &[u64]) -> bool {
    values.iter().all(|&x| x < field.characteristic())
}

fn fold(field: PrimeField, layer: &mut Vec<u64>, challenge: u64) {
    for i in 0..layer.len() / 2 {
        let f0 = layer[2 * i];
        let difference = field.subtract(layer[2 * i + 1], f0);
        layer[i] = field.add(f0, field.multiply(challenge, difference));
    }
    layer.truncate(layer.len() / 2);
}

fn eval(field: PrimeField, coefficients: &[u64], x: u64) -> u64 {
    coefficients
        .iter()
        .rev()
        .fold(0, |acc, &c| field.add(c, field.multiply(x, acc)))
}

fn specialize(field: PrimeField, powers: &[u32], point: &[u64], c: u64) -> u64 {
    powers.iter().zip(point).fold(c, |c, (&power, &x)| {
        field.multiply(c, field.pow(x, power.into()))
    })
}

fn cube_sum(field: PrimeField, powers: &[u32], coefficient: u64) -> u64 {
    let zero_powers = powers.iter().filter(|&&d| d == 0).count() as u64;
    field.multiply(coefficient, field.pow(2, zero_powers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    #[test]
    fn lagrange_extension_recovers_vertices_and_a_non_boolean_point() {
        let field = PrimeField::new(17).unwrap();
        let mle = MultilinearExtension::from_boolean_evaluations(field, vec![2, 4, 3, 10]).unwrap();
        for (i, y) in [2, 4, 3, 10].into_iter().enumerate() {
            assert_eq!(mle.evaluate(&[(i & 1) as u64, (i >> 1) as u64]), Ok(y));
        }
        assert_eq!(mle.evaluate(&[2, 3]), Ok((2 + 4 + 3 + 30) % 17));
        let proof = mle.prove(&[2, 3]).unwrap();
        assert_eq!(proof.initial_sum, 2);
        assert_eq!(proof.rounds, vec![vec![5, 9], vec![6, 11]]);
        assert!(
            SumCheckVerifier::new(field, vec![1, 1])
                .verify(2, &[2, 3], &proof, |r| mle.evaluate(r))
                .unwrap()
        );
    }

    #[test]
    fn general_sumcheck_rejects_bad_claims_degrees_rounds_and_oracles() {
        let field = PrimeField::new(17).unwrap();
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let p = Polynomial::from_expr(&(x.clone() * x * y + Expr::integer(3))).unwrap();
        let prover = SumCheckProver::from_polynomial(field, &p).unwrap();
        let verifier = SumCheckVerifier::new(field, vec![2, 1]);
        let r = &[4, 5];
        let proof = prover.prove(r).unwrap();
        assert_eq!(proof.initial_sum, 13);
        assert_eq!(proof.rounds, vec![vec![6, 0, 1], vec![3, 16]]);
        assert!(
            verifier
                .verify(13, r, &proof, |r| prover.evaluate(r))
                .unwrap()
        );
        assert!(
            !verifier
                .verify(14, r, &proof, |r| prover.evaluate(r))
                .unwrap()
        );
        assert!(!verifier.verify(13, r, &proof, |_| Ok(0)).unwrap());
        for dishonest in [vec![6, 0, 2], vec![6, 0, 1, 0], vec![6, 0, 18]] {
            let mut changed = proof.clone();
            changed.rounds[0] = dishonest;
            assert!(
                !verifier
                    .verify(13, r, &changed, |r| prover.evaluate(r))
                    .unwrap()
            );
        }
        assert_eq!(
            verifier.soundness_error(),
            BigRational::new(3.into(), 17.into())
        );
        assert!(verifier.completeness_error().is_zero());
        assert_eq!(
            verifier.verify_interactive(
                13,
                |prefix| prover.round_polynomial(prefix),
                |prefix, message| {
                    assert_eq!(message, proof.rounds[prefix.len()]);
                    r[prefix.len()]
                },
                |point| prover.evaluate(point)
            ),
            Ok(true)
        );
        assert_eq!(
            verifier.verify_interactive(
                13,
                |_| Ok(vec![0]),
                |_, _| unreachable!("invalid message is rejected before sampling"),
                |point| prover.evaluate(point)
            ),
            Ok(false)
        );
    }
}
