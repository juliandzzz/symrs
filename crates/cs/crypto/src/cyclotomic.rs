//! Exact negacyclic arithmetic in Z_q[x]/(x^n + 1), including twisted radix-two NTTs.

use rayon::prelude::*;
use symrs_algebra::modular::Zp64;
use thiserror::Error;

/// Maximum degree n of the cyclotomic modulus. n must be a power of two.
pub const MAX_RING_DIMENSION: usize = 1 << 20;
const PARALLEL_THRESHOLD: usize = 1 << 14;

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum CyclotomicError {
    #[error("ring dimension must be a power of two in 1..={MAX_RING_DIMENSION}")]
    InvalidDimension,
    #[error("coefficient modulus must be at least two")]
    InvalidModulus,
    #[error("coefficient sequence exceeds the ring dimension")]
    TooManyCoefficients,
    #[error("polynomials belong to different cyclotomic rings")]
    DifferentRings,
    #[error("schoolbook product needs {required} coefficient products; budget is {limit}")]
    SchoolbookLimit { required: u64, limit: u64 },
    #[error("NTT requires a prime modulus q congruent to 1 modulo 2n")]
    IncompatibleNttModulus,
    #[error("supplied NTT root does not have order 2n")]
    InvalidNttRoot,
    #[error("NTT root search exhausted after {tested} candidates")]
    RootSearchExhausted { tested: u64 },
    #[error("spectrum was computed using a different ring or NTT root")]
    DifferentTransform,
}

/// The power-of-two cyclotomic quotient, including composite coefficient moduli.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CyclotomicRing {
    dimension: usize,
    modulus: u64,
}

/// The canonical degree-<n representative in a particular ring.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NegacyclicPolynomial {
    ring: CyclotomicRing,
    coefficients: Vec<u64>,
}

/// A radix-two negacyclic transform for a verified primitive 2n-th root ψ.
#[derive(Debug)]
pub struct NttPlan {
    ring: CyclotomicRing,
    field: Zp64,
    root: u64,
    forward: TransformPowers,
    inverse: TransformPowers,
}

/// Evaluations at the ordered roots ψ^(2j+1) of x^n + 1.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NttSpectrum {
    ring: CyclotomicRing,
    root: u64,
    values: Vec<u64>,
}

impl CyclotomicRing {
    pub fn new(dimension: usize, modulus: u64) -> Result<Self, CyclotomicError> {
        if !dimension.is_power_of_two() || dimension > MAX_RING_DIMENSION {
            return Err(CyclotomicError::InvalidDimension);
        }
        if modulus < 2 {
            return Err(CyclotomicError::InvalidModulus);
        }
        Ok(Self { dimension, modulus })
    }

    /// Constructs a representative from at most n ascending coefficients, reducing them modulo q.
    pub fn polynomial(self, coefficients: &[u64]) -> Result<NegacyclicPolynomial, CyclotomicError> {
        if coefficients.len() > self.dimension {
            return Err(CyclotomicError::TooManyCoefficients);
        }
        let mut canonical = vec![0; self.dimension];
        for (residue, &coefficient) in canonical.iter_mut().zip(coefficients) {
            *residue = coefficient % self.modulus;
        }
        Ok(NegacyclicPolynomial {
            ring: self,
            coefficients: canonical,
        })
    }

    /// Searches at most `candidate_limit` residues for a primitive 2n-th root.
    pub fn ntt_plan(self, candidate_limit: u64) -> Result<NttPlan, CyclotomicError> {
        let field = self.ntt_field()?;
        let projection = (self.modulus - 1) / (2 * self.dimension as u64);
        let tested = candidate_limit.min(self.modulus - 2);
        for candidate in 2..2 + tested {
            let root = field.pow(candidate, projection);
            if self.valid_root(field, root) {
                return Ok(NttPlan::from_verified_root(self, field, root));
            }
        }
        Err(CyclotomicError::RootSearchExhausted { tested })
    }

    /// Builds a plan using a supplied root after verifying its multiplicative order.
    pub fn ntt_plan_with_root(self, root: u64) -> Result<NttPlan, CyclotomicError> {
        let field = self.ntt_field()?;
        let root = field.normalize(root);
        if !self.valid_root(field, root) {
            return Err(CyclotomicError::InvalidNttRoot);
        }
        Ok(NttPlan::from_verified_root(self, field, root))
    }

    fn ntt_field(self) -> Result<Zp64, CyclotomicError> {
        if !(self.modulus - 1).is_multiple_of(2 * self.dimension as u64) {
            return Err(CyclotomicError::IncompatibleNttModulus);
        }
        Zp64::new(self.modulus).ok_or(CyclotomicError::IncompatibleNttModulus)
    }

    fn valid_root(self, field: Zp64, root: u64) -> bool {
        field.pow(root, self.dimension as u64) == self.modulus - 1
    }
}

impl NegacyclicPolynomial {
    /// Returns exactly n canonical coefficients in ascending degree order.
    pub fn coefficients(&self) -> &[u64] {
        &self.coefficients
    }

    /// Multiplies by schoolbook negacyclic convolution, with an explicit n² work budget.
    pub fn multiply_schoolbook(
        &self,
        other: &Self,
        product_limit: u64,
    ) -> Result<Self, CyclotomicError> {
        if self.ring != other.ring {
            return Err(CyclotomicError::DifferentRings);
        }
        let dimension = self.ring.dimension;
        let required = (dimension as u64).pow(2);
        if required > product_limit {
            return Err(CyclotomicError::SchoolbookLimit {
                required,
                limit: product_limit,
            });
        }
        let product = |k| {
            schoolbook_coefficient(
                &self.coefficients,
                &other.coefficients,
                self.ring.modulus,
                k,
            )
        };
        let coefficients = if required >= (PARALLEL_THRESHOLD as u64) * 16 {
            (0..dimension).into_par_iter().map(product).collect()
        } else {
            (0..dimension).map(product).collect()
        };
        Ok(Self {
            ring: self.ring,
            coefficients,
        })
    }
}

impl NttPlan {
    pub fn primitive_root(&self) -> u64 {
        self.root
    }

    /// Evaluates a polynomial at the n roots of x^n + 1 in O(n log n).
    pub fn forward(
        &self,
        polynomial: &NegacyclicPolynomial,
    ) -> Result<NttSpectrum, CyclotomicError> {
        if polynomial.ring != self.ring {
            return Err(CyclotomicError::DifferentRings);
        }
        let mut values = polynomial.coefficients.clone();
        self.forward.apply_diagonal(self.field, &mut values);
        self.forward.radix_two(self.field, &mut values);
        Ok(NttSpectrum {
            ring: self.ring,
            root: self.root,
            values,
        })
    }

    /// Inverts the evaluation transform in O(n log n).
    pub fn inverse(&self, spectrum: &NttSpectrum) -> Result<NegacyclicPolynomial, CyclotomicError> {
        self.require_compatible(spectrum)?;
        let mut coefficients = spectrum.values.clone();
        self.inverse.radix_two(self.field, &mut coefficients);
        self.inverse.apply_diagonal(self.field, &mut coefficients);
        Ok(NegacyclicPolynomial {
            ring: self.ring,
            coefficients,
        })
    }

    /// Multiplies values at corresponding roots; incompatible roots cannot be mixed.
    pub fn pointwise_product(
        &self,
        left: &NttSpectrum,
        right: &NttSpectrum,
    ) -> Result<NttSpectrum, CyclotomicError> {
        self.require_compatible(left)?;
        self.require_compatible(right)?;
        let multiply = |(&a, &b)| self.field.mul(a, b);
        let values = if self.ring.dimension >= PARALLEL_THRESHOLD {
            left.values
                .par_iter()
                .zip(&right.values)
                .map(multiply)
                .collect()
        } else {
            left.values
                .iter()
                .zip(&right.values)
                .map(multiply)
                .collect()
        };
        Ok(NttSpectrum {
            ring: self.ring,
            root: self.root,
            values,
        })
    }

    /// Multiplies two polynomials using two forward transforms and one inverse transform.
    pub fn multiply(
        &self,
        left: &NegacyclicPolynomial,
        right: &NegacyclicPolynomial,
    ) -> Result<NegacyclicPolynomial, CyclotomicError> {
        let left = self.forward(left)?;
        let right = self.forward(right)?;
        self.inverse(&self.pointwise_product(&left, &right)?)
    }

    fn from_verified_root(ring: CyclotomicRing, field: Zp64, root: u64) -> Self {
        let inverse_root = field.inv(root).expect("primitive root is nonzero");
        let inverse_dimension = field
            .inv(ring.dimension as u64)
            .expect("dimension divides q-1");
        let forward = TransformPowers::new(field, ring.dimension, root, 1);
        let inverse = TransformPowers::new(field, ring.dimension, inverse_root, inverse_dimension);
        Self {
            ring,
            field,
            root,
            forward,
            inverse,
        }
    }

    fn require_compatible(&self, spectrum: &NttSpectrum) -> Result<(), CyclotomicError> {
        if spectrum.ring == self.ring && spectrum.root == self.root {
            Ok(())
        } else {
            Err(CyclotomicError::DifferentTransform)
        }
    }
}

impl NttSpectrum {
    /// Returns the evaluations in increasing exponent order (ψ, ψ³, …).
    pub fn evaluations(&self) -> &[u64] {
        &self.values
    }
}

#[derive(Debug)]
struct TransformPowers {
    diagonal: Vec<u64>,
    twiddles: Vec<u64>,
}

impl TransformPowers {
    fn new(field: Zp64, dimension: usize, root: u64, scale: u64) -> Self {
        let mut diagonal = Vec::with_capacity(dimension);
        extend_powers(&mut diagonal, field, root, scale, dimension);
        let mut twiddles = Vec::with_capacity(dimension - 1);
        for stage in 1..=dimension.trailing_zeros() {
            let width = 1 << stage;
            let increment = field.pow(root, (2 * dimension / width) as u64);
            extend_powers(&mut twiddles, field, increment, 1, width / 2);
        }
        Self { diagonal, twiddles }
    }

    fn apply_diagonal(&self, field: Zp64, values: &mut [u64]) {
        let multiply = |(value, &scale): (&mut u64, &u64)| *value = field.mul(*value, scale);
        if values.len() >= PARALLEL_THRESHOLD {
            values.par_iter_mut().zip(&self.diagonal).for_each(multiply);
        } else {
            values.iter_mut().zip(&self.diagonal).for_each(multiply);
        }
    }

    fn radix_two(&self, field: Zp64, values: &mut [u64]) {
        let dimension = values.len();
        let shift = usize::BITS - dimension.trailing_zeros();
        for index in 1..dimension {
            let reversed = index.reverse_bits() >> shift;
            if index < reversed {
                values.swap(index, reversed);
            }
        }
        for stage in 1..=dimension.trailing_zeros() {
            let width = 1 << stage;
            let half = width / 2;
            let twiddles = &self.twiddles[half - 1..width - 1];
            let transform = |chunk: &mut [u64]| transform_chunk(field, chunk, twiddles);
            if dimension >= PARALLEL_THRESHOLD && width < PARALLEL_THRESHOLD {
                values.par_chunks_exact_mut(width).for_each(transform);
            } else {
                values.chunks_exact_mut(width).for_each(transform);
            }
        }
    }
}

fn schoolbook_coefficient(left: &[u64], right: &[u64], modulus: u64, degree: usize) -> u64 {
    let dimension = left.len();
    let mut result = 0;
    for (i, &a) in left.iter().enumerate() {
        let j = (degree + dimension - i) & (dimension - 1);
        let product = ((u128::from(a) * u128::from(right[j])) % u128::from(modulus)) as u64;
        let term = if i > degree && product != 0 {
            modulus - product
        } else {
            product
        };
        let cutoff = modulus - term;
        result = if result >= cutoff {
            result - cutoff
        } else {
            result + term
        };
    }
    result
}

fn extend_powers(values: &mut Vec<u64>, field: Zp64, increment: u64, start: u64, count: usize) {
    let mut power = start;
    for _ in 0..count {
        values.push(power);
        power = field.mul(power, increment);
    }
}

fn transform_chunk(field: Zp64, chunk: &mut [u64], twiddles: &[u64]) {
    let (left, right) = chunk.split_at_mut(twiddles.len());
    let butterfly = |((a, b), &twiddle): ((&mut u64, &mut u64), &u64)| {
        let t = field.mul(*b, twiddle);
        (*a, *b) = (field.add(*a, t), field.sub(*a, t));
    };
    if twiddles.len() >= PARALLEL_THRESHOLD / 2 {
        left.par_iter_mut()
            .zip(right)
            .zip(twiddles)
            .for_each(butterfly);
    } else {
        left.iter_mut().zip(right).zip(twiddles).for_each(butterfly);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntt_product_matches_schoolbook_at_dimension_256() {
        let ring = CyclotomicRing::new(256, 7681).unwrap();
        let plan = ring.ntt_plan(128).unwrap();
        let left = ring
            .polynomial(&(0..256).map(|i| (5123 * i + 17) % 7681).collect::<Vec<_>>())
            .unwrap();
        let right = ring
            .polynomial(
                &(0..256)
                    .map(|i| (i * i * 75 + 2920) % 7681)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert_eq!(plan.inverse(&plan.forward(&left).unwrap()).unwrap(), left);
        assert_eq!(
            plan.multiply(&left, &right).unwrap(),
            left.multiply_schoolbook(&right, 256 * 256).unwrap()
        );
    }

    #[test]
    fn schoolbook_supports_moduli_without_a_full_negacyclic_ntt() {
        let ring = CyclotomicRing::new(256, 3329).unwrap();
        assert_eq!(
            ring.ntt_plan(256).unwrap_err(),
            CyclotomicError::IncompatibleNttModulus
        );
        let mut a = vec![0; 256];
        a[0] = 1;
        a[255] = 1;
        let a = ring.polynomial(&a).unwrap();
        let b = ring.polynomial(&[1, 1]).unwrap();
        let product = a.multiply_schoolbook(&b, 256 * 256).unwrap();
        let mut expected = vec![0; 256];
        expected[1] = 1;
        expected[255] = 1;
        assert_eq!(product.coefficients(), &expected);
        assert!(matches!(
            a.multiply_schoolbook(&b, 256 * 256 - 1),
            Err(CyclotomicError::SchoolbookLimit { .. })
        ));
    }

    #[test]
    fn spectrum_is_in_odd_root_evaluation_order() {
        let ring = CyclotomicRing::new(4, 17).unwrap();
        let plan = ring.ntt_plan_with_root(2).unwrap();
        let p = ring.polynomial(&[1, 2, 3, 4]).unwrap();
        let field = Zp64::new(17).unwrap();
        let expected: Vec<_> = (0..4)
            .map(|j| {
                let x = field.pow(2, 2 * j + 1);
                p.coefficients()
                    .iter()
                    .rev()
                    .fold(0, |acc, &a| field.add(field.mul(acc, x), a))
            })
            .collect();
        assert_eq!(plan.forward(&p).unwrap().evaluations(), expected);
        let other = ring.ntt_plan_with_root(8).unwrap();
        assert_eq!(
            other.inverse(&plan.forward(&p).unwrap()),
            Err(CyclotomicError::DifferentTransform)
        );
    }

    #[test]
    fn wraps_with_a_negative_sign_in_composite_and_wide_moduli() {
        for modulus in [2, 16, u64::MAX] {
            let ring = CyclotomicRing::new(4, modulus).unwrap();
            let a = ring.polynomial(&[0, 0, 0, 1]).unwrap();
            let b = ring.polynomial(&[0, 0, modulus - 1]).unwrap();
            assert_eq!(
                a.multiply_schoolbook(&b, 16).unwrap().coefficients(),
                &[0, 1, 0, 0]
            );
            assert_eq!(
                a.multiply_schoolbook(&b, 15),
                Err(CyclotomicError::SchoolbookLimit {
                    required: 16,
                    limit: 15
                })
            );
        }
    }

    #[test]
    fn transform_preconditions_and_dimension_one() {
        assert_eq!(
            CyclotomicRing::new(3, 7),
            Err(CyclotomicError::InvalidDimension)
        );
        assert_eq!(
            CyclotomicRing::new(256, 3329)
                .unwrap()
                .ntt_plan(64)
                .unwrap_err(),
            CyclotomicError::IncompatibleNttModulus
        );
        let ring = CyclotomicRing::new(1, 7).unwrap();
        assert_eq!(
            ring.ntt_plan(0).unwrap_err(),
            CyclotomicError::RootSearchExhausted { tested: 0 }
        );
        assert_eq!(
            ring.ntt_plan_with_root(1).unwrap_err(),
            CyclotomicError::InvalidNttRoot
        );
        let p = ring.polynomial(&[6]).unwrap();
        assert_eq!(
            ring.ntt_plan(5)
                .unwrap()
                .multiply(&p, &p)
                .unwrap()
                .coefficients(),
            &[1]
        );
    }

    #[test]
    fn parallel_stages_match_a_known_negacyclic_rotation() {
        let dimension = PARALLEL_THRESHOLD;
        let modulus = 65537;
        let ring = CyclotomicRing::new(dimension, modulus).unwrap();
        let plan = ring.ntt_plan(32).unwrap();
        let input: Vec<_> = (0..dimension as u64)
            .map(|i| (89 * i + 7) % modulus)
            .collect();
        let polynomial = ring.polynomial(&input).unwrap();
        let mut monomial = vec![0; dimension];
        monomial[dimension - 1] = 1;
        let monomial = ring.polynomial(&monomial).unwrap();
        let expected: Vec<_> = input[1..]
            .iter()
            .map(|&a| (modulus - a) % modulus)
            .chain([input[0]])
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let product = pool
            .install(|| plan.multiply(&polynomial, &monomial))
            .unwrap();
        assert_eq!(product.coefficients(), expected);
    }
}
